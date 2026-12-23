import { mkdir, writeFile, rename } from "node:fs/promises"
import { randomUUID } from "node:crypto"
import { join } from "node:path"

export const AgencyPlugin = async ({ client }) => {
  const root = process.env.AGENCY_PTY_STATE
  const pending = new Map()
  const submissions = new Map()
  async function bindSession(sessionId) {
    try {
      // Always report: tool calls also move the host's active session, so only
      // the host can tell which reports are repeats.
      await post("/agpolicy/bind_session", { session_id: sessionId, source: "chat.message" })
    } catch (error) {
      console.error("[Agency] session binding failed:", error)
    }
  }
  async function emit(event) {
    const dir = join(root, "events")
    await mkdir(dir, { recursive: true })
    const path = join(dir, `${Date.now()}-${randomUUID()}`)
    await writeFile(path + ".tmp", JSON.stringify(event))
    await rename(path + ".tmp", path + ".json")
  }
  async function post(path, body) {
    const response = await fetch(process.env.AGPOLICY_BASE_URL.replace(/\/$/, "") + path, {
      method: "POST",
      headers: { "Content-Type": "application/json", Authorization: "Bearer " + process.env.AGPOLICY_TOKEN },
      body: JSON.stringify(body),
      signal: AbortSignal.timeout(5000),
    })
    if (!response.ok) throw new Error(`agpolicy HTTP ${response.status}`)
    return response.json()
  }
  return {
    "chat.message": async (input, output) => {
      const submission = { session_id: input.sessionID, submission_id: output.message.id,
        prompt: output.parts.filter(p => p.type === "text").map(p => p.text).join("\n") }
      submissions.set(input.sessionID, submission)
    },
    event: async ({ event }) => {
      if (event.type === "message.part.updated") {
        const part = event.properties.part
        const submission = submissions.get(part.sessionID)
        // chat.message runs before persistence and other plugins can reject it.
        // A committed, matching user text part is the acceptance boundary.
        if (submission && !submission.acknowledged && part.messageID === submission.submission_id && part.type === "text" && part.text === submission.prompt) {
          submission.acknowledged = true
          await bindSession(submission.session_id)
          await emit({ session_id: submission.session_id, submission_id: submission.submission_id, kind: "submit", prompt: submission.prompt })
        }
        return
      }
      if (event.type !== "session.idle" && event.type !== "session.error") return
      const sessionID = event.properties.sessionID
      const submission = submissions.get(sessionID)
      if (!submission) return
      // Read native committed messages. An idle notification by itself is not
      // success: cancellation and errors also make the session idle. Session
      // errors have no parent ID, so never stamp them with the newest submission;
      // recover the error from a committed message with the matching parent.
      const response = await client.session.messages({ path: { id: sessionID } })
      if (response.error) {
        await emit({ ...submission, kind: "error", error: JSON.stringify(response.error) })
        return
      }
      const messages = response.data || []
      // Everything the agent answered since the submission's prompt. When OpenCode
      // compacts mid-submission it continues under a synthetic user message, so the
      // final answer's parent is not the prompt; its summaries are not answers.
      const start = messages.findIndex(m => m.info.id === submission.submission_id)
      const replies = start < 0
        ? messages.filter(m => m.info.role === "assistant" && m.info.parentID === submission.submission_id)
        : messages.slice(start + 1).filter(m => m.info.role === "assistant" && !m.info.summary)
      const reply = replies.at(-1)
      if (!reply) return
      if (reply.info.error) {
        await emit({ ...submission, kind: reply.info.error.name === "MessageAbortedError" ? "interrupt" : "error", error: JSON.stringify(reply.info.error) })
        return
      }
      if (!reply.info.time.completed || !reply.info.finish || reply.info.finish === "tool-calls") return
      const text = reply.parts.filter(p => p.type === "text" && !p.synthetic).map(p => p.text).join("\n")
      await emit({ ...submission, kind: "stop", text,
        input_tokens: replies.reduce((sum, m) => sum + (m.info.tokens?.input || 0), 0),
        output_tokens: replies.reduce((sum, m) => sum + (m.info.tokens?.output || 0), 0) })
    },
    "tool.execute.before": async (input, output) => {
      const decision = await post("/agpolicy/check_tool", {
        tool_name: input.tool,
        tool_input: output.args,
        ...(input.sessionID ? { session_id: input.sessionID } : {}),
      })
      if (decision.decision !== "allow") throw new Error(decision.reason || "denied by agpolicy")
      if (decision.call_id) pending.set(input.callID, decision.call_id)
    },
    "tool.execute.after": async (input, output) => {
      const callId = pending.get(input.callID)
      pending.delete(input.callID)
      if (callId) {
        try {
          await post("/agpolicy/complete_tool", { call_id: callId, result: output.output, error: null })
        } catch (error) {
          console.error("[Agency] tool completion telemetry failed:", error)
        }
      }
    },
  }
}
