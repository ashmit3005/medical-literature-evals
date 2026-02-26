import { BookOpen } from 'lucide-react'

export default function Citations({ citations }) {
  if (!citations || citations.length === 0) return null

  return (
    <div className="animate-fade-in rounded-xl border border-zinc-800 bg-zinc-900 p-6">
      <div className="flex items-center gap-2 mb-4">
        <BookOpen className="w-3.5 h-3.5 text-zinc-500" />
        <span className="text-[11px] uppercase tracking-wider text-zinc-500 font-medium">
          Evidence ({citations.length} cited)
        </span>
      </div>

      <div className="space-y-3">
        {citations.map((cite, i) => (
          <div
            key={i}
            className="bg-zinc-800/50 rounded-lg p-3 border border-zinc-700/50 hover:border-indigo-500/30 transition-colors"
          >
            <div className="text-xs text-indigo-400 font-medium mb-1">
              [{cite.citation_key}]
            </div>
            <p className="text-xs text-zinc-400 leading-relaxed">
              {cite.finding}
            </p>
          </div>
        ))}
      </div>
    </div>
  )
}
