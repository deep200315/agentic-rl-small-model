import type { LanguageMode, Message, ToolCall } from "../api.ts";
import { LANGUAGE_TAG } from "../format.ts";

/** Pretty-prints JSON tool output; anything else is shown as sent. */
function pretty(text: string): string {
  try {
    return JSON.stringify(JSON.parse(text), null, 2);
  } catch {
    return text;
  }
}

function ToolCallView({ call }: { call: ToolCall }) {
  const args = Object.keys(call.arguments).length === 0 ? "" : JSON.stringify(call.arguments, null, 2);
  return (
    <div className="tool-call">
      <span className="tool-call-head">
        <span className="mono strong">{call.name}</span>
        <span className="muted mono">{call.id}</span>
      </span>
      {args ? <pre className="code">{args}</pre> : <span className="muted">no arguments</span>}
    </div>
  );
}

/**
 * The conversation as the agent saw it. Customer and agent text carries the task's language tag so
 * Telugu and Devanagari pick the right fonts; tool output is JSON from the fake bank.
 */
export function Transcript({ messages, language }: { messages: Message[]; language: LanguageMode }) {
  const lang = LANGUAGE_TAG[language];
  const toolNames = new Map(messages.flatMap((m) => m.tool_calls.map((c) => [c.id, c.name] as const)));

  return (
    <ol className="transcript">
      {messages.map((m, i) => {
        if (m.role === "system") {
          return (
            <li key={i} className="msg msg-system">
              <details>
                <summary>System prompt</summary>
                <pre className="code wrap">{m.content}</pre>
              </details>
            </li>
          );
        }
        if (m.role === "tool") {
          const name = m.tool_call_id === null ? undefined : toolNames.get(m.tool_call_id);
          return (
            <li key={i} className="msg msg-tool">
              <span className="msg-role">
                Tool result{name && <span className="mono"> · {name}</span>}
                {m.tool_call_id && <span className="muted mono"> · {m.tool_call_id}</span>}
              </span>
              <pre className="code wrap">{pretty(m.content)}</pre>
            </li>
          );
        }
        const who = m.role === "user" ? "Customer" : "Agent";
        return (
          <li key={i} className={`msg msg-${m.role}`}>
            <span className="msg-role">{who}</span>
            {m.content && (
              <p className="msg-text" lang={lang}>
                {m.content}
              </p>
            )}
            {m.tool_calls.map((c) => (
              <ToolCallView key={c.id} call={c} />
            ))}
            {!m.content && m.tool_calls.length === 0 && <span className="muted">(empty message)</span>}
          </li>
        );
      })}
    </ol>
  );
}
