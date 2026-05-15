/* ------------------------------------------------------------------ */
/*  Helpers                                                            */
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

function conceptValueFor(token: Token, name: string): number {
  const c = token.concepts.find((x) => x.name === name);
  return c ? c.value : 0;
}

function dominantConceptInfo(
  token: Token,
  concepts: ConceptInfo[]
): { info: ConceptInfo | null; value: number } {
  if (!token.concepts.length) return { info: null, value: 0 };
  const top = [...token.concepts].sort((a, b) => b.value - a.value)[0];
  return {
    info: concepts.find((c) => c.name === top.name) ?? null,
    value: top.value,
  };
}

function displayTextFor(token: Token): string {
  return token.text.replace(/▁/g, " ");
}

/* ------------------------------------------------------------------ */
/*  TokenSpan — inline token with hover/click + tooltip                */
/* ------------------------------------------------------------------ */

interface TokenSpanProps {
  token: Token;
  concepts: ConceptInfo[];
  isActive: boolean;
  isPinned: boolean;
  isGenerated: boolean;
  onHover: (t: Token | null) => void;
  onClick: (t: Token) => void;
}

export function TokenSpan({
  token,
  concepts,
  isActive,
  isPinned,
  isGenerated,
  onHover,
  onClick,
}: TokenSpanProps) {
  const dom = dominantConceptInfo(token, concepts);
  const display = displayTextFor(token);

  const tokenColor = dom.info && dom.value > 0.2 ? dom.info.color : undefined;
  const bgOpacity = isActive
    ? isPinned
      ? "bg-violet-500/20"
      : "bg-white/10"
    : "hover:bg-white/5";

  return (
    <span
      className={`inline cursor-pointer rounded px-0.5 py-0 transition-all duration-100 ${bgOpacity} ${
        isPinned ? "ring-1 ring-violet-400/50" : ""
      }`}
      style={tokenColor ? { color: tokenColor } : undefined}
      onMouseEnter={() => onHover(token)}
      onMouseLeave={() => onHover(null)}
      onClick={() => onClick(token)}
      title={`${display} (token #${token.index})`}
    >
      {display}
    </span>
  );
}

/* ------------------------------------------------------------------ */
/*  ConceptSidebar — right panel for active token                      */
/* ------------------------------------------------------------------ */

interface ConceptSidebarProps {
  token: Token;
  concepts: ConceptInfo[];
  pinned: boolean;
}

export function ConceptSidebar({ token, concepts, pinned }: ConceptSidebarProps) {
  const display = displayTextFor(token);

  return (
    <div className="p-4 space-y-5">
      {/* Token identity */}
      <div>
        <div className="flex items-center gap-2 mb-1">
          {pinned && (
            <svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="#a78bfa" strokeWidth="2.5" strokeLinecap="round" strokeLinejoin="round">
              <path d="M12 2l3.09 6.26L22 9.27l-5 4.87 1.18 6.88L12 17.77l-6.18 3.25L7 14.14 2 9.27l6.91-1.01L12 2z" />
            </svg>
          )}
          <span className="text-[10px] text-zinc-600 uppercase tracking-wider">
            Token #{token.index}
          </span>
        </div>
        <div className="text-lg font-mono font-bold text-white">
          {display || <span className="text-zinc-600 italic">(empty)</span>}
        </div>
      </div>

      {/* Dominant concept */}
      {(() => {
        const dom = dominantConceptInfo(token, concepts);
        if (!dom.info || dom.value < 0.15) return null;
        return (
          <div className="flex items-center gap-2 px-3 py-2 rounded-lg bg-white/5">
            <div
              className="w-3 h-3 rounded-full"
              style={{ backgroundColor: dom.info.color }}
            />
            <span className="text-sm font-medium" style={{ color: dom.info.color }}>
              {dom.info.name}
            </span>
            <span className="text-xs text-zinc-500 ml-auto">
              {Math.round(dom.value * 100)}%
            </span>
          </div>
        );
      })()}

      {/* All concept bars */}
      <div className="space-y-2.5">
        {concepts
          .map((c) => ({ ...c, val: conceptValueFor(token, c.name) }))
          .sort((a, b) => b.val - a.val)
          .map((concept) => (
            <div key={concept.name} className="group/concept">
              <div className="flex items-center justify-between mb-1">
                <div className="flex items-center gap-1.5">
                  <div
                    className="w-1.5 h-1.5 rounded-full"
                    style={{ backgroundColor: concept.color }}
                  />
                  <span className="text-xs text-zinc-400 group-hover/concept:text-zinc-200 transition-colors">
                    {concept.name}
                  </span>
                </div>
                <span className="text-xs font-mono text-zinc-500">
                  {(concept.val * 100).toFixed(0)}%
                </span>
              </div>
              <div className="h-1.5 bg-white/5 rounded-full overflow-hidden">
                <div
                  className="h-full rounded-full transition-all duration-300"
                  style={{
                    width: `${concept.val * 100}%`,
                    backgroundColor: concept.color,
                    opacity: 0.2 + concept.val * 0.8,
                  }}
                />
              </div>
            </div>
          ))}
      </div>

      {/* Description */}
      {(() => {
        const dom = dominantConceptInfo(token, concepts);
        if (!dom.info || dom.value < 0.15) return null;
        return (
          <div className="pt-2 border-t border-white/5">
            <p className="text-xs text-zinc-500 leading-relaxed">
              {dom.info.description}
            </p>
          </div>
        );
      })()}
    </div>
  );
}

/* ------------------------------------------------------------------ */
/*  ConceptLegend                                                      */
/* ------------------------------------------------------------------ */

interface ConceptLegendProps {
  concepts: ConceptInfo[];
}

export function ConceptLegend({ concepts }: ConceptLegendProps) {
  return (
    <div className="flex flex-wrap gap-x-3 gap-y-0.5">
      {concepts.map((c) => (
        <div
          key={c.name}
          className="flex items-center gap-1 cursor-default"
          title={c.description}
        >
          <div
            className="w-1.5 h-1.5 rounded-full"
            style={{ backgroundColor: c.color }}
          />
          <span className="text-[10px] text-zinc-500">{c.name}</span>
        </div>
      ))}
    </div>
  );
}

/* ------------------------------------------------------------------ */
/*  EmptySidebar                                                       */
/* ------------------------------------------------------------------ */

export function EmptySidebar() {
  return (
    <div className="flex flex-col items-center justify-center h-full p-6 text-center">
      <div className="w-10 h-10 rounded-xl bg-white/5 flex items-center justify-center mb-3">
        <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.5" className="text-zinc-600">
          <circle cx="11" cy="11" r="8" />
          <path d="m21 21-4.35-4.35" />
        </svg>
      </div>
      <p className="text-xs text-zinc-600 leading-relaxed">
        Hover over a token to see its concept activations
      </p>
      <p className="text-[10px] text-zinc-700 mt-1">
        Click a token to pin it here
      </p>
    </div>
  );
}
