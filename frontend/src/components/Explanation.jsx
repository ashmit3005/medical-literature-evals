import { FileText, Brain, Gauge, AlertCircle } from 'lucide-react'

function Section({ icon: Icon, title, children, className = '' }) {
  return (
    <div className={className}>
      <div className="flex items-center gap-2 mb-2">
        <Icon className="w-3.5 h-3.5 text-zinc-500" />
        <span className="text-[11px] uppercase tracking-wider text-zinc-500 font-medium">{title}</span>
      </div>
      {children}
    </div>
  )
}

function highlightCitations(text) {
  if (!text) return text
  return text.replace(
    /\[([^\]]+)\]/g,
    '<span class="text-indigo-400 font-medium">[$1]</span>'
  )
}

export default function Explanation({ explanation }) {
  if (!explanation) return null

  return (
    <div className="animate-fade-in rounded-xl border border-zinc-800 bg-zinc-900 p-6 space-y-5">
      <Section icon={FileText} title="Clinical Summary">
        <p
          className="text-sm text-zinc-300 leading-relaxed"
          dangerouslySetInnerHTML={{ __html: highlightCitations(explanation.summary) }}
        />
      </Section>

      <Section icon={Brain} title="Physiological Reasoning">
        <p className="text-sm text-zinc-400 leading-relaxed">
          {explanation.physiological_reasoning}
        </p>
      </Section>

      <Section icon={Gauge} title="Confidence Context">
        <p className="text-sm text-zinc-400 leading-relaxed">
          {explanation.confidence_context}
        </p>
      </Section>

      {explanation.clinical_note && (
        <Section icon={AlertCircle} title="Clinical Note" className="bg-amber-500/5 rounded-lg p-4 -mx-1 border border-amber-500/10">
          <p className="text-sm text-amber-300 leading-relaxed">
            {explanation.clinical_note}
          </p>
        </Section>
      )}
    </div>
  )
}
