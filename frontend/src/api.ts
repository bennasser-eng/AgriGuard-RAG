export interface Source {
  nom_produit?: string;
  numero_amm?: string;
  culture?: string;
  type_usage?: string;
  content?: string;
  [key: string]: unknown;
}

export interface ChatResponse {
  answer: string;
  sources: Source[];
  query_complexity: string;
}

const API_URL = import.meta.env.VITE_API_URL ?? "http://localhost:8000";

export function getToken(): string | null {
  return localStorage.getItem("token");
}

export function logout() {
  localStorage.removeItem("token");
}

export async function login(email: string, password: string): Promise<string> {
  const res = await fetch(`${API_URL}/api/auth/login`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ email, password }),
  });
  if (!res.ok) throw new Error("Email ou mot de passe incorrect.");
  const data = await res.json();
  localStorage.setItem("token", data.access_token);
  return data.access_token;
}

export async function register(email: string, password: string): Promise<string> {
  const res = await fetch(`${API_URL}/api/auth/register`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ email, password }),
  });
  if (!res.ok) throw new Error("Cet email est déjà utilisé.");
  const data = await res.json();
  localStorage.setItem("token", data.access_token);
  return data.access_token;
}


export async function askChat(question: string, culture?: string | null, conversationId?: number | null): Promise<ChatResponse & { conversation_id?: number | null }> {
  const token = getToken();
  const res = await fetch(`${API_URL}/api/ask`, {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
      ...(token ? { Authorization: `Bearer ${token}` } : {}),
    },
    body: JSON.stringify({ question, filters: culture ? { culture } : {}, conversation_id: conversationId ?? null }),
  });
  if (!res.ok) throw new Error(`Erreur ${res.status}`);
  return res.json();
}


export interface ConversationItem {
  id: number;
  title: string;
  created_at: string;
}

export async function listConversations(): Promise<ConversationItem[]> {
  const token = getToken();
  if (!token) return [];
  const res = await fetch(`${API_URL}/api/conversations`, {
    headers: { Authorization: `Bearer ${token}` },
  });
  if (!res.ok) return [];
  return res.json();
}

export async function getConversation(id: number): Promise<{ messages: { role: "user" | "assistant"; content: string }[] }> {
  const token = getToken();
  const res = await fetch(`${API_URL}/api/conversations/${id}`, {
    headers: { Authorization: `Bearer ${token}` },
  });
  if (!res.ok) throw new Error(`Erreur ${res.status}`);
  return res.json();
}

export async function deleteConversation(id: number): Promise<void> {
  const token = getToken();
  await fetch(`${API_URL}/api/conversations/${id}`, {
    method: "DELETE",
    headers: { Authorization: `Bearer ${token}` },
  });
}

export async function askChatStream(
  question: string,
  culture: string | null,
  conversationId: number | null,
  onChunk: (text: string) => void,
  onDone: (data: { sources: Source[]; query_complexity: string; conversation_id?: number | null }) => void
): Promise<void> {
  const token = getToken();
  const res = await fetch(`${API_URL}/api/ask/stream`, {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
      ...(token ? { Authorization: `Bearer ${token}` } : {}),
    },
    body: JSON.stringify({ question, filters: culture ? { culture } : {}, conversation_id: conversationId ?? null }),
  });
  if (!res.ok || !res.body) throw new Error(`Erreur ${res.status}`);
  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    const parts = buffer.split("\n\n");
    buffer = parts.pop() ?? "";
    for (const part of parts) {
      if (!part.startsWith("data: ")) continue;
      const data = JSON.parse(part.slice(6));
      if (data.chunk) onChunk(data.chunk);
      if (data.done) onDone(data);
    }
  }
}