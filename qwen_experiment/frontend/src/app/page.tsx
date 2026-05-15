"use client";

import { useState, useEffect, useRef, useCallback } from "react";
import {
  TokenSpan,
  ConceptSidebar,
  ConceptLegend,
  EmptySidebar,
} from "@/components/concept-components";

/* ------------------------------------------------------------------ */
/*  Types                                                              */
/* ------------------------------------------------------------------ */

interface ConceptInfo {
  name: string;
  description: string;
  color: string;
}

interface TokenConcept {
  name: string;
  value: number;
}

interface Token {
  id: number;
  text: string;
  index: number;
  concepts: TokenConcept[];
}

interface GenerationResult {
  input_text: string;
  generated_text: string;
  input_tokens: Token[];
  generated_tokens: Token[];
}

/* ------------------------------------------------------------------ */
/*  Main Page                                                          */
/* ------------------------------------------------------------------ */

const API_URL = "/api";

export default function Home() {
  const [prompt, setPrompt] = useState("");
  const [defaultPrompt, setDefaultPrompt] = useState("Once upon a time there was");
  const [maxTokens, setMaxTokens] = useState(64);
  const [temperature, setTemperature] = useState(0.7);
  const [result, setResult] = useState<GenerationResult | null>(null);
  const [concepts, setConcepts] = useState<ConceptInfo[]>([]);
  const [loading, setLoading] = useState(false);
  const [focusedToken, setFocusedToken] = useState<Token | null>(null);
  const [pinnedToken, setPinnedToken] = useState<Token | null>(null);
  const [health, setHealth] = useState<{ gpu: string; connected: boolean }>({
    gpu: "",
    connected: false,
  });
  const [error, setError] = useState<string | null>(null);
  const inputRef = useRef<HTMLTextAreaElement>(null);
  const chatEndRef = useRef<HTMLDivElement>(null);

  const activeToken = pinnedToken ?? focusedToken;

  // Load concepts on mount
  useEffect(() => {
    fetch(`${API_URL}/concepts`)
      .then((r) => r.json())
      .then((data) => setConcepts(data.concepts ?? []))
      .catch(() => {});
    fetch(`${API_URL}/health`)
      .then((r) => r.json())
      .then((d) =>
        setHealth({ gpu: `${d.gpu ?? d.device} · ${d.model}`, connected: true })
      )
      .catch(() => setHealth({ gpu: "disconnected", connected: false }));
  }, []);

  // Auto-scroll to bottom of chat
  useEffect(() => {
    chatEndRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [result, loading]);

  async function handleGenerate() {
    const text = prompt || defaultPrompt;
    if (!text.trim()) return;
    setLoading(true);
    setError(null);
    setPinnedToken(null);
    setFocusedToken(null);

    try {
      const res = await fetch(`${API_URL}/generate`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          text,
          max_tokens: maxTokens,
          temperature,
        }),
      });
      if (!res.ok) throw new Error(`Server ${res.status}`);
      const data: GenerationResult = await res.json();
      setResult(data);
      setDefaultPrompt(text);
    } catch (e: any) {
      setError(e.message);
    } finally {
      setLoading(false);
    }
  }

  function handleTokenHover(token: Token | null) {
    if (!pinnedToken) {
      setFocusedToken(token);
    }
  }

  function handleTokenClick(token: Token) {
    if (pinnedToken?.id === token.id) {
      setPinnedToken(null);
    } else {
      setPinnedToken(token);
    }
  }

  function handleClear() {
    setPinnedToken(null);
    setFocusedToken(null);
  }

  const allTokens = result ? [...result.input_tokens, ...result.generated_tokens] : [];

  return (
    <div className="flex h-screen bg-[#212121] text-white overflow-hidden">
      {/* ── Left: Chat Area (2/3) ── */}
      <div className="flex-1 flex flex-col min-w-0">
        {/* Chat content */}
        <div className="flex-1 overflow-y-auto">
          {!result && !loading ? (
            /* Empty state */
            <div className="flex flex-col items-center justify-center h-full px-6">
              <div className="w-14 h-14 rounded-2xl bg-[#2f2f2f] flex items-center justify-center mb-5">
                <span className="text-2xl">⬡</span>
              </div>
              <h2 className="text-xl font-semibold text-zinc-300 mb-1.5">
                Concept Bottleneck Generator
              </h2>
              <p className="text-sm text-zinc-500 max-w-sm text-center leading-relaxed mb-8">
                Enter a prompt to generate text with per-token concept activations.
                Hover tokens to inspect — click to pin.
              </p>
              <div className="grid grid-cols-1 sm:grid-cols-2 gap-2 max-w-xl w-full">
                {[
                  "The weather today is absolutely",
                  "This movie was truly",
                  "I think that the government should",
                  "In the year 3024 humanity",
                ].map((suggestion) => (
                  <button
                    key={suggestion}
                    onClick={() => {
                      setPrompt(suggestion);
                      inputRef.current?.focus();
                    }}
                    className="text-left px-4 py-3 bg-[#2f2f2f] hover:bg-[#383838] rounded-xl text-sm text-zinc-400 transition-colors border border-transparent hover:border-zinc-600"
                  >
                    {suggestion}
                  </button>
                ))}
              </div>
            </div>
          ) : (
            /* Chat messages */
            <div className="max-w-3xl mx-auto px-6 py-8 space-y-6">
              {/* User prompt */}
              <div className="flex justify-end">
                <div className="max-w-[80%] px-4 py-3 bg-[#323232] rounded-2xl text-sm leading-relaxed">
                  {result?.input_text || defaultPrompt}
                </div>
              </div>

              {/* Model response */}
              {result && (
                <div className="flex justify-start">
                  <div className="max-w-[90%] space-y-4">
                    {/* Input tokens section */}
                    <div className="px-4 py-3 bg-[#2f2f2f] rounded-2xl">
                      <div className="text-[10px] text-zinc-600 uppercase tracking-wider mb-2">
                        Input
                      </div>
                      <div className="text-sm leading-loose">
                        {result.input_tokens.map((token) => (
                          <TokenSpan
                            key={`in-${token.id}`}
                            token={token}
                            concepts={concepts}
                            isActive={activeToken?.id === token.id}
                            isPinned={pinnedToken?.id === token.id}
                            isGenerated={false}
                            onHover={handleTokenHover}
                            onClick={handleTokenClick}
                          />
                        ))}
                      </div>
                    </div>

                    {/* Generated tokens section */}
                    <div className="px-4 py-3 bg-[#2f2f2f] rounded-2xl">
                      <div className="text-[10px] text-violet-400/60 uppercase tracking-wider mb-2">
                        Generated
                      </div>
                      <div className="text-sm leading-loose">
                        {result.generated_tokens.map((token) => (
                          <TokenSpan
                            key={`gen-${token.id}`}
                            token={token}
                            concepts={concepts}
                            isActive={activeToken?.id === token.id}
                            isPinned={pinnedToken?.id === token.id}
                            isGenerated={true}
                            onHover={handleTokenHover}
                            onClick={handleTokenClick}
                          />
                        ))}
                      </div>
                    </div>

                    <div className="text-[10px] text-zinc-600">
                      {result.input_tokens.length} input tokens · {result.generated_tokens.length} generated tokens
                    </div>
                  </div>
                </div>
              )}

              {loading && (
                <div className="flex justify-start">
                  <div className="px-4 py-3 bg-[#2f2f2f] rounded-2xl">
                    <div className="flex items-center gap-2">
                      <div className="w-2 h-2 border-2 border-violet-400/30 border-t-violet-400 rounded-full animate-spin" />
                      <span className="text-sm text-zinc-500">Generating...</span>
                    </div>
                  </div>
                </div>
              )}

              <div ref={chatEndRef} />
            </div>
          )}
        </div>

        {/* ── Bottom input bar ── */}
        <div className="border-t border-[#323232] bg-[#212121] px-4 py-3">
          <div className="max-w-3xl mx-auto">
            {error && (
              <div className="mb-2 px-3 py-2 bg-red-500/10 border border-red-500/20 rounded-lg text-red-300 text-xs">
                {error}
              </div>
            )}

            <div className="flex items-end gap-2 bg-[#2f2f2f] rounded-xl px-4 py-2 border border-[#3e3e3e] focus-within:border-zinc-600 transition-colors">
              <textarea
                ref={inputRef}
                value={prompt}
                onChange={(e) => setPrompt(e.target.value)}
                placeholder="Message CBL..."
                rows={1}
                disabled={loading}
                onKeyDown={(e) => {
                  if (e.key === "Enter" && !e.shiftKey) {
                    e.preventDefault();
                    handleGenerate();
                  }
                }}
                className="flex-1 bg-transparent text-white text-sm placeholder-zinc-600 focus:outline-none resize-none max-h-32"
                style={{
                  minHeight: "24px",
                  maxHeight: "128px",
                }}
              />

              <div className="flex items-center gap-2 shrink-0">
                <div className="flex items-center gap-1.5 text-[11px] text-zinc-500 mr-1">
                  <input
                    type="range"
                    min={0.1}
                    max={2}
                    step={0.1}
                    value={temperature}
                    onChange={(e) => setTemperature(Number(e.target.value))}
                    className="w-12 accent-violet-500"
                    title={`Temperature: ${temperature.toFixed(1)}`}
                  />
                  <input
                    type="number"
                    min={1}
                    max={256}
                    value={maxTokens}
                    onChange={(e) => setMaxTokens(Number(e.target.value))}
                    className="w-10 bg-[#252525] border border-[#3e3e3e] rounded px-1.5 py-0.5 text-center text-white text-[11px] focus:outline-none"
                    title="Max tokens"
                  />
                </div>

                <button
                  onClick={handleGenerate}
                  disabled={loading || (!prompt.trim() && !defaultPrompt)}
                  className="w-7 h-7 flex items-center justify-center rounded-lg bg-violet-600 hover:bg-violet-500 disabled:opacity-30 disabled:cursor-not-allowed transition-all"
                >
                  {loading ? (
                    <div className="w-3 h-3 border-2 border-white/20 border-t-white rounded-full animate-spin" />
                  ) : (
                    <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="white" strokeWidth="2.5" strokeLinecap="round" strokeLinejoin="round">
                      <path d="M5 12h14M12 5l7 7-7 7" />
                    </svg>
                  )}
                </button>
              </div>
            </div>

            <div className="flex items-center justify-between mt-2 px-1">
              <span className="text-[10px] text-zinc-600">
                {health.connected ? `● ${health.gpu}` : "⚠ Offline"}
              </span>
              <span className="text-[10px] text-zinc-700">
                Temp {temperature.toFixed(1)} · Max {maxTokens}
              </span>
            </div>
          </div>
        </div>
      </div>

      {/* ── Right: Concept Sidebar (1/3) ── */}
      <div className="w-80 lg:w-96 border-l border-[#323232] bg-[#1e1e1e] flex flex-col overflow-hidden">
        {/* Sidebar header */}
        <div className="flex items-center justify-between px-4 py-3 border-b border-[#323232]">
          <span className="text-xs font-semibold text-zinc-400 uppercase tracking-wider">
            Concepts
          </span>
          {pinnedToken && (
            <button
              onClick={handleClear}
              className="text-[10px] text-zinc-500 hover:text-white transition-colors flex items-center gap-1"
            >
              <svg width="10" height="10" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="3" strokeLinecap="round">
                <path d="M18 6L6 18M6 6l12 12" />
              </svg>
              Unpin
            </button>
          )}
        </div>

        {/* Concept legend */}
        <div className="px-4 py-2 border-b border-[#2a2a2a]">
          <ConceptLegend concepts={concepts} />
        </div>

        {/* Sidebar content */}
        <div className="flex-1 overflow-y-auto">
          {activeToken ? (
            <ConceptSidebar token={activeToken} concepts={concepts} pinned={!!pinnedToken} />
          ) : (
            <EmptySidebar />
          )}
        </div>
      </div>
    </div>
  );
}
