import ReactMarkdown from "react-markdown";

import remarkGfm from "remark-gfm";

import { useState, useEffect, useRef } from "react";

import { askChatStream, login, register, logout, getToken, listConversations, getConversation, deleteConversation, type ConversationItem, type ChatResponse } 
from "./api";

import "./App.css";


type Message = {
  role: "user" | "assistant";
  content: string;

  sources?: ChatResponse["sources"];

  complexity?: string;

};


const CULTURES = ["Toutes", "Blé", "Orge", "Maïs", "Maïs doux", "Tournesol", "Porte graine - Maïs"];


const SUGGESTIONS = [
  "Quels sont les produits homologués sur blé, et quelles sont leurs doses maximales ?",

  "Quelle est la dose maximale de SARACEN DELTA sur orge ?",

  "Quels produits sont autorisés sur maïs, et pour quels usages ?",

  "Quels produits sont homologués sur tournesol ?",

];


function App() {

  const [messages, setMessages] = useState<Message[]>([]);

  const [input, setInput] = useState("");

  const [loading, setLoading] = useState(false);

  const [error, setError] = useState("");

  const [culture, setCulture] = useState("Toutes");

  const [token, setToken] = useState<string | null>(getToken());

  const [email, setEmail] = useState("");

  const [password, setPassword] = useState("");

  const [authError, setAuthError] = useState("");

  const [conversations, setConversations] = useState<ConversationItem[]>([]);

  const [currentConvId, setCurrentConvId] = useState<number | null>(null);


  useEffect(() => {

    if (token) listConversations().then(setConversations);

    else setConversations([]);

  }, [token]);


  const messagesRef = useRef<HTMLDivElement>(null)


  useEffect(() => {

      messagesRef.current?.scrollTo({ top: messagesRef.current.scrollHeight, behavior: "smooth" });

    }, [messages]);


  async function send(questionText?: string) {

      const question = (questionText ?? input).trim();

      if (!question || loading) return;

      setInput("");

      setError("");

      setMessages((m) => [...m, { role: "user", content: question }]);

      setLoading(true);

      try {

        const cultureValue = culture === "Toutes" ? null : culture.toLowerCase();

        setMessages((m) => [...m, { role: "assistant", content: "" }]);

        await askChatStream(question, cultureValue, currentConvId,

          (chunk) => {

            setMessages((m) => {

              const copy = [...m];

              copy[copy.length - 1] = { ...copy[copy.length - 1], content: copy[copy.length - 1].content + chunk };

              return copy;

            });

          },

          (done) => {

            setMessages((m) => {

              const copy = [...m];

              copy[copy.length - 1] = { ...copy[copy.length - 1], sources: done.sources, complexity: done.query_complexity };

              return copy;

            });

            if (done.conversation_id) {

              setCurrentConvId(done.conversation_id);

              if (token) listConversations().then(setConversations);

            }

          }

        );

      } catch (e) {
        const msg = e instanceof Error ? e.message : "";
        if (msg.includes("429")) {
          setError(
            token
              ? "Limite atteinte : 30 messages par jour. Reviens demain."
              : "Limite atteinte : 5 messages par jour en invité. Crée un compte gratuit pour passer à 30 messages par jour."
          );
        } else {
          setError("Le backend ne répond pas. Vérifie qu'il tourne sur le port 8000.");
        }
      } finally {

        setLoading(false);

      }

   }

    

  async function openConversation(id: number) {

    const data = await getConversation(id);

    setCurrentConvId(id);

    setMessages(data.messages.map((m) => ({ role: m.role, content: m.content })));

  }


  async function handleDeleteConversation(id: number) {

    await deleteConversation(id);

    setConversations((c) => c.filter((x) => x.id !== id));

    if (currentConvId === id) { setCurrentConvId(null); setMessages([]); }

  }


  async function handleAuth(mode: "login" | "register") {

    setAuthError("");

    try {

      const t = mode === "login" ? await login(email, password) : await register(email, password);

      setToken(t);

    } catch (e) {

      setAuthError(e instanceof Error ? e.message : "Erreur de connexion.");

    }

  }


  return (

    <div className="layout">

      <aside className="sidebar">

        <h1>🌱 AgriGuard</h1>

        <p>Assistant phytosanitaire E-Phy</p>

        <button className="new" onClick={() => { setMessages([]); setCurrentConvId(null); }}>+ Nouvelle conversation</button>

        {token && conversations.length > 0 && (

          <div className="conv-list">

            {conversations.map((c) => (

              <div key={c.id} className={`conv-item ${c.id === currentConvId ? "active" : ""}`} onClick={() => openConversation(c.id)}>

                <span>{c.title}</span>

                <button onClick={(e) => { e.stopPropagation(); handleDeleteConversation(c.id); }}>🗑️</button>

              </div>

            ))}

          </div>

        )}

        <h3 className="side-title">Cibler une culture</h3>

        <select className="side-select" value={culture} onChange={(e) => setCulture(e.target.value)}>

          {CULTURES.map((c) => <option key={c}>{c}</option>)}

        </select>

        <div className="auth-box">

          {token ? (

            <>

              <p className="auth-status">✅ Connecté — 30 messages / jour</p>

              <button className="auth-btn" onClick={() => { logout(); setToken(null); }}>Déconnexion</button>

            </>

          ) : (

            <>

              <p className="auth-status">👤 Invité — 5 messages / jour</p>

              <input className="auth-input" type="email" value={email} onChange={(e) => setEmail(e.target.value)} placeholder="Email" />

              <input className="auth-input" type="password" value={password} onChange={(e) => setPassword(e.target.value)} placeholder="Mot de passe (8+ caractères)" />

              <button className="auth-btn" onClick={() => handleAuth("login")}>Connexion</button>

              <button className="auth-btn secondary" onClick={() => handleAuth("register")}>Créer un compte</button>

              {authError && <p className="auth-error">{authError}</p>}

            </>

          )}

        </div>

      </aside>


      <main className="main">

        <header className="header">

          <h2>Chat AgriGuard</h2>

          <p>Pose une question sur un produit, une culture, un ravageur.</p>

        </header>

        <div className="messages" ref={messagesRef}>

          {messages.length === 0 && (

            <div className="empty">

              <p style={{ fontSize: 32 }}>🌱</p>

              <p>Comment puis-je vous aider aujourd'hui ?</p>

              <p>Vérification des AMM, doses maximales, DAR, ZNT et mélanges autorisés.</p>

              <div className="suggestions">

                {SUGGESTIONS.map((s) => <button key={s} onClick={() => send(s)}>{s}</button>)}

              </div>

            </div>

          )}

          {messages.map((msg, i) => (

            <div key={i} className={`row ${msg.role}`}>

              <div className="bubble">

                {msg.complexity && msg.role === "assistant" && <div className="complexity">Niveau d'analyse : {msg.complexity}</div>}

                <ReactMarkdown remarkPlugins={[remarkGfm]}>{msg.content.replace(/\n{3,}/g, "\n\n")}</ReactMarkdown>

                {msg.sources && msg.sources.length > 0 && (

                  <details className="sources">

                    <summary>📑 Fiches officielles associées (E-Phy) ({msg.sources.length})</summary>

                    {msg.sources.map((s, j) => (

                      <div key={j} className="source-card">

                        <b>{s.nom_produit ?? "Produit"}</b>

                        {s.numero_amm ? ` — AMM ${s.numero_amm}` : ""}

                        {s.culture ? ` — ${s.culture}` : ""}

                        <div className="source-content">

                          <ReactMarkdown remarkPlugins={[remarkGfm]}>{s.content ?? ""}</ReactMarkdown>

                        </div>

                      </div>

                    ))}

                  </details>

                )}

              </div>

            </div>

          ))}

          {loading && <p className="loading">AgriGuard réfléchit…</p>}

          {error && <p className="error">{error}</p>}

        </div>

        <div className="input-bar">

          <input value={input} onChange={(e) => setInput(e.target.value)} onKeyDown={(e) => e.key === "Enter" && send()} placeholder="Écris ta question…" />

          <button onClick={() => send()} disabled={loading}>Envoyer</button>

        </div>

      </main>

    </div>

  );

}


export default App;
