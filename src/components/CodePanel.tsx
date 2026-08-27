import { useMemo, useState } from "react";
import Prism from "prismjs";
import "prismjs/components/prism-python";
import "prismjs/components/prism-markdown";
import { SOURCE_FILES } from "../data";

/** Split Prism HTML into lines while keeping multi-line token spans intact. */
function splitHighlighted(html: string): string[] {
  const lines: string[] = [];
  let current = "";
  const openTags: string[] = [];
  let i = 0;
  while (i < html.length) {
    const ch = html[i];
    if (ch === "<") {
      const end = html.indexOf(">", i);
      if (end === -1) break;
      const tag = html.slice(i, end + 1);
      if (tag.startsWith("</")) openTags.pop();
      else if (!tag.endsWith("/>")) openTags.push(tag);
      current += tag;
      i = end + 1;
    } else if (ch === "\n") {
      let closed = current;
      for (let k = 0; k < openTags.length; k++) closed += "</span>";
      lines.push(closed);
      current = openTags.join("");
      i++;
    } else {
      current += ch;
      i++;
    }
  }
  lines.push(current);
  return lines;
}

function highlight(content: string, lang: string): string[] {
  if (lang === "python") {
    return splitHighlighted(Prism.highlight(content, Prism.languages.python, "python"));
  }
  if (lang === "markdown") {
    return splitHighlighted(Prism.highlight(content, Prism.languages.markdown, "markdown"));
  }
  return content.split("\n").map((l) =>
    l.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;")
  );
}

function download(filename: string, content: string) {
  const blob = new Blob([content], { type: "text/plain;charset=utf-8" });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  a.click();
  URL.revokeObjectURL(url);
}

export function fileIcon(name: string) {
  if (name.endsWith(".py"))
    return (
      <svg width="13" height="13" viewBox="0 0 16 16" fill="none" aria-hidden>
        <path d="M8 1.5c-2.6 0-3.5 1.1-3.5 2.6v1.6h7v.8H4.1C2.4 6.5 1.3 7.7 1.3 9.6c0 1.7 1 2.9 2.7 2.9h1.2v-1.7c0-1.4 1.2-2.4 2.6-2.4h3.4c1.4 0 2.3-1 2.3-2.4V4.1c0-1.5-1.2-2.6-3.5-2.6H8z" fill="#45d0c8"/>
        <path d="M8 14.5c2.6 0 3.5-1.1 3.5-2.6v-1.6h-7v-.8h7.4c1.7 0 2.8-1.2 2.8-3.1 0-1.7-1-2.9-2.7-2.9h-1.2v1.7c0 1.4-1.2 2.4-2.6 2.4H4.8c-1.4 0-2.3 1-2.3 2.4v1.9c0 1.5 1.2 2.6 3.5 2.6H8z" fill="#ffb224"/>
      </svg>
    );
  if (name.endsWith(".md"))
    return (
      <svg width="13" height="13" viewBox="0 0 16 16" fill="none" aria-hidden>
        <rect x="1" y="3.5" width="14" height="9" rx="1.5" stroke="#8ca0b8" strokeWidth="1.3"/>
        <path d="M3.5 10V6l2 2.2L7.5 6v4M10.5 6v3m0 0L9 7.6m1.5 1.4L12 7.6" stroke="#8ca0b8" strokeWidth="1.1" strokeLinecap="round" strokeLinejoin="round"/>
      </svg>
    );
  return (
    <svg width="13" height="13" viewBox="0 0 16 16" fill="none" aria-hidden>
      <path d="M4.5 1.8h5L12.5 5v9.2H4.5z" stroke="#8ca0b8" strokeWidth="1.2" strokeLinejoin="round"/>
      <path d="M9.5 1.8V5h3M6.3 8h4.4M6.3 10.4h4.4" stroke="#8ca0b8" strokeWidth="1.1" strokeLinecap="round"/>
    </svg>
  );
}

interface Props {
  active: string;
  onSelect: (name: string) => void;
}

export default function CodePanel({ active, onSelect }: Props) {
  const file = SOURCE_FILES.find((f) => f.name === active) ?? SOURCE_FILES[0];
  const [copied, setCopied] = useState(false);

  const lines = useMemo(() => highlight(file.content, file.lang), [file]);
  const kb = (file.content.length / 1024).toFixed(1);

  const copy = async () => {
    try {
      await navigator.clipboard.writeText(file.content);
    } catch {
      const ta = document.createElement("textarea");
      ta.value = file.content;
      document.body.appendChild(ta);
      ta.select();
      document.execCommand("copy");
      ta.remove();
    }
    setCopied(true);
    setTimeout(() => setCopied(false), 1600);
  };

  const bundle = () => {
    const joined = SOURCE_FILES.map(
      (f) =>
        "### " +
        f.name +
        " " +
        "=".repeat(Math.max(4, 66 - f.name.length)) +
        "\n\n" +
        f.content +
        "\n"
    ).join("\n\n");
    download("saari_framework_source.txt", joined);
  };

  return (
    <div className="grid lg:grid-cols-[264px_1fr] gap-5">
      {/* ------- file tree ------- */}
      <aside className="panel corner-tick p-4 self-start lg:sticky lg:top-24">
        <p className="font-mono text-[10px] tracking-[0.22em] text-ink-400 uppercase mb-3">
          saari / project tree
        </p>
        <ul className="space-y-1">
          {SOURCE_FILES.map((f) => {
            const isActive = f.name === file.name;
            return (
              <li key={f.name}>
                <button
                  onClick={() => onSelect(f.name)}
                  className={`w-full text-left px-2.5 py-2 rounded-sm border transition-all duration-200 group flex items-center gap-2.5 ${
                    isActive
                      ? "bg-ink-800/90 border-amber-sig/50"
                      : "border-transparent hover:bg-ink-800/50 hover:border-ink-600"
                  }`}
                >
                  <span className={`shrink-0 transition-transform duration-200 ${isActive ? "" : "group-hover:translate-x-0.5"}`}>
                    {fileIcon(f.name)}
                  </span>
                  <span className="min-w-0 flex-1">
                    <span className={`block font-mono text-[13px] leading-tight ${isActive ? "text-amber-soft" : "text-ink-200"}`}>
                      {f.name}
                    </span>
                    <span className="block text-[10.5px] text-ink-400 leading-snug mt-0.5 truncate">
                      {f.role.split("·")[0].trim()}
                    </span>
                  </span>
                  <span className="font-mono text-[10px] text-ink-400 shrink-0">
                    {(f.content.length / 1024).toFixed(1)}K
                  </span>
                </button>
              </li>
            );
          })}
        </ul>
        <button
          onClick={bundle}
          className="mt-4 w-full font-mono text-[11px] tracking-wider uppercase py-2.5 border border-teal-sig/40 text-teal-soft hover:bg-teal-sig/10 hover:border-teal-sig transition-colors duration-200"
        >
          ↓ download full bundle
        </button>
      </aside>

      {/* ------- code viewer ------- */}
      <section className="panel min-w-0">
        <header className="flex flex-wrap items-center gap-x-4 gap-y-2 px-4 py-3 border-b border-ink-700/60 bg-ink-900/70">
          <span className="flex items-center gap-2 font-mono text-[13px] text-ink-100">
            {fileIcon(file.name)}
            {file.name}
          </span>
          <span className="hidden md:block text-[11px] text-ink-400 flex-1 truncate">{file.role}</span>
          <span className="font-mono text-[10.5px] text-ink-400 ml-auto">
            {lines.length} lines · {kb} KB
          </span>
          <button
            onClick={copy}
            className={`font-mono text-[11px] tracking-wider uppercase px-3 py-1.5 border transition-all duration-200 ${
              copied
                ? "border-teal-sig text-teal-soft bg-teal-sig/10"
                : "border-ink-600 text-ink-200 hover:border-amber-sig/70 hover:text-amber-soft"
            }`}
          >
            {copied ? "copied ✓" : "copy"}
          </button>
          <button
            onClick={() => download(file.name, file.content)}
            className="font-mono text-[11px] tracking-wider uppercase px-3 py-1.5 border border-ink-600 text-ink-200 hover:border-amber-sig/70 hover:text-amber-soft transition-all duration-200"
          >
            ↓ save
          </button>
        </header>

        <div className="code-pane overflow-auto max-h-[74vh] min-h-[420px] bg-[#0a0f19]">
          <table className="w-full border-collapse font-mono">
            <tbody>
              {lines.map((line, i) => (
                <tr key={i} className="code-line align-top">
                  <td className="select-none text-right pr-4 pl-4 text-ink-600 w-[3.4em] sticky left-0 bg-[#0a0f19] text-[11px] leading-[1.62]">
                    {i + 1}
                  </td>
                  <td
                    className="whitespace-pre pr-6 text-[12.6px] leading-[1.62]"
                    dangerouslySetInnerHTML={{ __html: line || " " }}
                  />
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>
    </div>
  );
}
