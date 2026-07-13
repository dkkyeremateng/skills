/**
 * One UI event — the minimal contract every interface (REPL, headless CLI, eval)
 * renders. Mirrors the Python scaffolds' AgentEvent so the same adapter pattern
 * and eval harness apply.
 *
 * kinds:
 *   status      app-level line
 *   reasoning   streamed model thinking (rendered dim)
 *   tool_start  a tool call began (tool, detail = args JSON)
 *   tool_end    a tool call finished (durationMs, ok, detail = result snippet)
 *   token       streamed answer text
 *   usage       cumulative token counts for the turn (tokensIn/Out/Cache)
 *   final       the answer; always the last event of a successful run
 *   error       fatal; always the last event of a failed run
 */
export type AgentEventKind =
  | "status"
  | "reasoning"
  | "tool_start"
  | "tool_end"
  | "token"
  | "usage"
  | "final"
  | "error";

export interface AgentEvent {
  kind: AgentEventKind;
  text: string;
  agent?: string;
  tool?: string;
  detail?: string;
  durationMs?: number;
  ok?: boolean;
  callId?: string;
  tokensIn?: number;
  tokensOut?: number;
  tokensCache?: number;
}

export function ev(kind: AgentEventKind, text: string, extra: Partial<AgentEvent> = {}): AgentEvent {
  return { kind, text, ...extra };
}
