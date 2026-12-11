import { useState } from "react";

const API_URL = import.meta.env.VITE_API_URL || "http://localhost:8000";

export default function App() {
  const [messages, setMessages] = useState([
    {
      role: "assistant",
      text: "Assalam-o-Alaikum! I can help with Punjab, Pakistan driving licences: learner permits, regular licences, renewals, international and duplicate licences, fees, and traffic fines. Ask in English, Urdu, or Roman Urdu."
    }
  ]);
  const [input, setInput] = useState("");
  const [loading, setLoading] = useState(false);

  async function sendMessage(e) {
    e.preventDefault();
    const question = input.trim();
    if (!question || loading) return;

    setMessages(prev => [...prev, { role: "user", text: question }]);
    setInput("");
    setLoading(true);

    try {
      const response = await fetch(`${API_URL}/api/chat`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ message: question })
      });
      const data = await response.json();
      if (!response.ok) throw new Error(data.detail || "Server error");

      setMessages(prev => [...prev, {
        role: "assistant",
        text: data.answer,
        sources: data.sources || []
      }]);
    } catch (err) {
      setMessages(prev => [...prev, {
        role: "assistant",
        text: `I could not reach the assistant service. ${err.message}`
      }]);
    } finally {
      setLoading(false);
    }
  }

  return (
    <main className="page">
      <section className="chat-shell">
        <header className="header">
          <div className="mark">DL</div>
          <div>
            <h1>Punjab Driving Licence Assistant</h1>
            <p>Punjab, Pakistan · English · اردو · Roman Urdu</p>
          </div>
          <span className="status"><i /> Dataset assistant</span>
        </header>

        <div className="notice">
          Answers are based on the available dataset. Verify changing fees and rules on the official DLIMS Punjab website.
        </div>

        <section className="messages" aria-live="polite">
          {messages.map((m, i) => (
            <article className={`message ${m.role}`} key={i}>
              <div className="bubble">
                <div className="role">{m.role === "user" ? "You" : "Assistant"}</div>
                <p dir="auto">{m.text}</p>
                {m.sources?.length > 0 && (
                  <div className="sources">
                    <strong>Sources</strong>
                    {m.sources.map((s, j) => (
                      <a key={j} href={s.url} target="_blank" rel="noreferrer">
                        {s.title} <small>({s.last_updated || "date unavailable"})</small>
                      </a>
                    ))}
                  </div>
                )}
              </div>
            </article>
          ))}
          {loading && <div className="typing">Searching the dataset and preparing an answer…</div>}
        </section>

        <form className="composer" onSubmit={sendMessage}>
          <input
            value={input}
            onChange={e => setInput(e.target.value)}
            placeholder="Ask about learner permit, fees, renewal…"
            maxLength={1000}
            aria-label="Your question"
          />
          <button disabled={loading || !input.trim()}>{loading ? "..." : "Send"}</button>
        </form>
        <footer>For information only · Do not share your CNIC, password, or private credentials in chat.</footer>
      </section>
    </main>
  );
}
