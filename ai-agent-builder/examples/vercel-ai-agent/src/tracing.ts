/**
 * Optional OpenTelemetry tracing, built from the AgentEvent stream.
 *
 * No-op unless BOTH hold: the OTel packages are installed (the "tracing extra":
 * `npm i @opentelemetry/api @opentelemetry/sdk-trace-node @opentelemetry/exporter-trace-otlp-http`)
 * AND tracing is enabled via env (`AGENT_TRACING=1` or any
 * `OTEL_EXPORTER_OTLP_ENDPOINT`). Fake runs are never traced.
 *
 * Like the Python scaffolds, it consumes only the generic AgentEvent stream, so
 * it never touches adapter internals. Emits GenAI-convention spans (invoke_agent
 * parent + execute_tool children). Vendor routing is via standard OTLP env vars
 * (Langfuse / LangSmith / Phoenix / any collector).
 */
import type { AgentEvent } from "./events.js";
import { costUsd } from "./pricing.js";

export const SERVICE_NAME = "vercel-ai-agent";

function enabled(): boolean {
  const flag = (process.env.AGENT_TRACING ?? "").toLowerCase();
  if (["1", "true", "yes"].includes(flag)) return true;
  return Boolean(process.env.OTEL_EXPORTER_OTLP_ENDPOINT);
}

let tracerPromise: Promise<any> | null = null;
// The provider we registered, kept so the process can flush before it exits —
// BatchSpanProcessor buffers for seconds, so without an explicit shutdown a
// short CLI run exports nothing.
let provider: any = null;

async function getTracer(): Promise<any> {
  if (tracerPromise) return tracerPromise;
  tracerPromise = (async () => {
    try {
      // Non-literal specifiers so TS does not require the optional deps at build.
      const apiSpec = "@opentelemetry/api";
      const nodeSpec = "@opentelemetry/sdk-trace-node";
      const otlpSpec = "@opentelemetry/exporter-trace-otlp-http";
      const api = await import(apiSpec);
      const node = await import(nodeSpec);
      const otlp = await import(otlpSpec);
      // sdk-trace-node 2.x dropped `addSpanProcessor`; processors are constructor args.
      provider = new node.NodeTracerProvider({
        spanProcessors: [new node.BatchSpanProcessor(new otlp.OTLPTraceExporter())],
      });
      provider.register();
      return api.trace.getTracer(SERVICE_NAME);
    } catch (e) {
      // Tracing was explicitly asked for, so say why it is off instead of
      // silently degrading to a no-op (packages missing, bad endpoint, …).
      provider = null;
      process.stderr.write(
        `warning: tracing disabled — ${e instanceof Error ? e.message : String(e)}\n` +
          "  install the tracing extra: npm i @opentelemetry/api @opentelemetry/sdk-trace-node @opentelemetry/exporter-trace-otlp-http\n",
      );
      return null;
    }
  })();
  return tracerPromise;
}

/**
 * Flush and shut down the tracer provider, if one was ever created. Safe to call
 * unconditionally (a no-op when tracing never started); every exit path awaits
 * it so buffered spans actually reach the collector.
 */
export async function shutdownTracing(): Promise<void> {
  if (!provider) return;
  const p = provider;
  provider = null;
  try {
    await p.forceFlush?.();
    await p.shutdown?.();
  } catch {
    /* best-effort: never fail a run because the collector is unreachable */
  }
}

export interface TraceCtx {
  userMsg: string;
  sessionId: string;
  model: string;
  fake: boolean;
}

export async function* traced(
  events: AsyncGenerator<AgentEvent>,
  ctx: TraceCtx,
): AsyncGenerator<AgentEvent> {
  const tracer = ctx.fake || !enabled() ? null : await getTracer();
  if (!tracer) {
    yield* events;
    return;
  }
  const span = tracer.startSpan(`invoke_agent ${SERVICE_NAME}`);
  span.setAttribute("gen_ai.operation.name", "invoke_agent");
  span.setAttribute("gen_ai.agent.name", SERVICE_NAME);
  span.setAttribute("gen_ai.conversation.id", ctx.sessionId);
  span.setAttribute("gen_ai.request.model", ctx.model);
  span.setAttribute("gen_ai.input.messages", ctx.userMsg.slice(0, 2000));
  const toolSpans = new Map<string, any>();
  let finalText = "";
  try {
    for await (const e of events) {
      if (e.kind === "tool_start") {
        const ts = tracer.startSpan(`execute_tool ${e.tool ?? ""}`);
        ts.setAttribute("gen_ai.operation.name", "execute_tool");
        ts.setAttribute("gen_ai.tool.name", e.tool ?? "");
        if (e.callId) ts.setAttribute("gen_ai.tool.call.id", e.callId);
        if (e.detail) ts.setAttribute("gen_ai.tool.call.arguments", e.detail.slice(0, 2000));
        toolSpans.set(e.callId ?? e.tool ?? "", ts);
      } else if (e.kind === "tool_end") {
        const ts = toolSpans.get(e.callId ?? e.tool ?? "");
        if (ts) {
          if (e.detail) ts.setAttribute("gen_ai.tool.call.result", e.detail.slice(0, 2000));
          ts.end();
          toolSpans.delete(e.callId ?? e.tool ?? "");
        }
      } else if (e.kind === "usage") {
        span.setAttribute("gen_ai.usage.input_tokens", e.tokensIn ?? 0);
        span.setAttribute("gen_ai.usage.output_tokens", e.tokensOut ?? 0);
        if (e.tokensCache) span.setAttribute("gen_ai.usage.cached_input_tokens", e.tokensCache);
        const cost = costUsd(ctx.model, e.tokensIn ?? 0, e.tokensOut ?? 0, e.tokensCache ?? 0);
        if (cost !== null) span.setAttribute("gen_ai.usage.cost_usd", Number(cost.toFixed(6)));
      } else if (e.kind === "final") {
        finalText = e.text;
      }
      yield e;
    }
    if (finalText) span.setAttribute("gen_ai.output.messages", finalText.slice(0, 2000));
  } finally {
    for (const ts of toolSpans.values()) ts.end();
    span.end();
  }
}
