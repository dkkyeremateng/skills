/**
 * Demo tools. `agent.ts` hands these to `streamText({ tools })`; the AI SDK
 * turns the zod `inputSchema` into the tool's JSON schema and `description` into
 * its description. Replace or extend with your own domain tools.
 */
import { tool } from "ai";
import { z } from "zod";

export const wordCount = tool({
  description: "Count the number of words in the given text.",
  inputSchema: z.object({ text: z.string().describe("the text to count words in") }),
  execute: async ({ text }) => text.trim().split(/\s+/).filter(Boolean).length,
});

export const currentDate = tool({
  description: "Return today's date in ISO format (YYYY-MM-DD).",
  inputSchema: z.object({}),
  execute: async () => new Date().toISOString().slice(0, 10),
});
