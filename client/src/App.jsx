import { useState, useRef, useEffect } from "react";
import "./App.css";

function App() {
  const [input, setInput] = useState("");
  const [loading, setLoading] = useState(false);
  const [messages, setMessages] = useState([
    {
      role: "bot",
      text: "Welcome to 4SightAI! How may I help you?",
      time: new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" }),
    },
  ]);

  const chatEndRef = useRef(null);

  // Auto-scroll to the latest message
  useEffect(() => {
    chatEndRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages, loading]);

  const sendMessage = async (e) => {
    e.preventDefault();
    if (!input.trim() || loading) return;

    const currentTime = new Date().toLocaleTimeString([], {
      hour: "2-digit",
      minute: "2-digit",
    });

    const userMsg = { role: "user", text: input, time: currentTime };
    setMessages((prev) => [...prev, userMsg]);
    setInput("");
    setLoading(true);

    try {
      const res = await fetch("http://localhost:5000/api/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ message: userMsg.text }),
      });
      const data = await res.json();
      setMessages((prev) => [
        ...prev,
        {
          role: "bot",
          text: data.reply || "Sorry, I couldn't process that request.",
          time: new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" }),
        },
      ]);
    } catch (err) {
      setMessages((prev) => [
        ...prev,
        {
          role: "bot",
          text: "Unable to reach the 4SightAI server. Please check your connection.",
          time: new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" }),
        },
      ]);
    }
    setLoading(false);
  };

  return (
    <div className="page-wrapper">
      <div className="chat-widget">
        {/* Header */}
        <div className="chat-header">
          <div className="brand-info">
            <div className="bot-avatar">4S</div>
            <div>
              <h3>4SightAI Assistant</h3>
              <span className="status-badge">
                <span className="status-dot"></span> Online
              </span>
            </div>
          </div>
          <button
            className="clear-btn"
            title="Clear Chat"
            onClick={() =>
              setMessages([
                {
                  role: "bot",
                  text: "Welcome to 4SightAI! How may I help you?",
                  time: new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" }),
                },
              ])
            }
          >
            Reset
          </button>
        </div>

        {/* Messages Area */}
        <div className="chat-body">
          {messages.map((m, i) => (
            <div key={i} className={`message-row ${m.role === "user" ? "user-row" : "bot-row"}`}>
              {m.role === "bot" && <div className="mini-avatar">4S</div>}
              <div className={`bubble ${m.role === "user" ? "user-bubble" : "bot-bubble"}`}>
                <p>{m.text}</p>
                <span className="timestamp">{m.time}</span>
              </div>
            </div>
          ))}

          {loading && (
            <div className="message-row bot-row">
              <div className="mini-avatar">4S</div>
              <div className="bubble bot-bubble typing-bubble">
                <span></span>
                <span></span>
                <span></span>
              </div>
            </div>
          )}
          <div ref={chatEndRef} />
        </div>

        {/* Input Footer */}
        <form className="chat-footer" onSubmit={sendMessage}>
          <input
            type="text"
            value={input}
            onChange={(e) => setInput(e.target.value)}
            placeholder="Type your message to 4SightAI..."
            disabled={loading}
          />
          <button type="submit" disabled={loading || !input.trim()}>
            <svg viewBox="0 0 24 24" width="20" height="20" fill="currentColor">
              <path d="M2.01 21L23 12 2.01 3 2 10l15 2-15 2z" />
            </svg>
          </button>
        </form>
      </div>
    </div>
  );
}

export default App;