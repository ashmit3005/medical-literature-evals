const STATE_CONFIG = {
  // Stress states
  stress: { label: 'STRESS', color: 'text-red-400', bg: 'bg-red-500/10', border: 'border-red-500/20', barColor: 'bg-red-500', glow: 'shadow-red-500/10' },
  baseline: { label: 'BASELINE', color: 'text-emerald-400', bg: 'bg-emerald-500/10', border: 'border-emerald-500/20', barColor: 'bg-emerald-500', glow: 'shadow-emerald-500/10' },
  amusement: { label: 'AMUSEMENT', color: 'text-amber-400', bg: 'bg-amber-500/10', border: 'border-amber-500/20', barColor: 'bg-amber-500', glow: 'shadow-amber-500/10' },
  // Arrhythmia states
  normal: { label: 'NORMAL', color: 'text-emerald-400', bg: 'bg-emerald-500/10', border: 'border-emerald-500/20', barColor: 'bg-emerald-500', glow: 'shadow-emerald-500/10' },
  ventricular: { label: 'VENTRICULAR', color: 'text-red-400', bg: 'bg-red-500/10', border: 'border-red-500/20', barColor: 'bg-red-500', glow: 'shadow-red-500/10' },
  supraventricular: { label: 'SUPRAVENTRICULAR', color: 'text-amber-400', bg: 'bg-amber-500/10', border: 'border-amber-500/20', barColor: 'bg-amber-500', glow: 'shadow-amber-500/10' },
  // Respiratory states
  tachypnea: { label: 'TACHYPNEA', color: 'text-orange-400', bg: 'bg-orange-500/10', border: 'border-orange-500/20', barColor: 'bg-orange-500', glow: 'shadow-orange-500/10' },
  bradypnea: { label: 'BRADYPNEA', color: 'text-blue-400', bg: 'bg-blue-500/10', border: 'border-blue-500/20', barColor: 'bg-blue-500', glow: 'shadow-blue-500/10' },
  distress: { label: 'RESPIRATORY DISTRESS', color: 'text-red-400', bg: 'bg-red-500/10', border: 'border-red-500/20', barColor: 'bg-red-500', glow: 'shadow-red-500/10' },
}

const PROB_COLORS = {
  baseline: 'bg-emerald-500', stress: 'bg-red-500', amusement: 'bg-amber-500',
  normal: 'bg-emerald-500', ventricular: 'bg-red-500', supraventricular: 'bg-amber-500',
  tachypnea: 'bg-orange-500', bradypnea: 'bg-blue-500', distress: 'bg-red-500',
  respiratory_rate: 'bg-cyan-500', risk_score: 'bg-orange-500', prediction_std: 'bg-zinc-500',
}

export default function StateCard({ prediction, processing }) {
  if (!prediction) return null

  const config = STATE_CONFIG[prediction.predicted_state] || STATE_CONFIG.baseline
  const isCorrect = prediction.predicted_state === prediction.ground_truth

  return (
    <div className={`animate-fade-in rounded-xl border ${config.border} ${config.bg} p-6 shadow-lg ${config.glow}`}>
      <div className="flex items-start justify-between mb-5">
        <div>
          <div className="text-[11px] uppercase tracking-wider text-zinc-500 font-medium mb-1">
            Current State
          </div>
          <div className={`text-3xl font-bold ${config.color} tracking-tight`}>
            {config.label}
          </div>
        </div>
        <div className="text-right">
          <div className="text-3xl font-bold text-zinc-100">
            {Math.round(prediction.confidence * 100)}%
          </div>
          <div className="text-[11px] text-zinc-500 mt-0.5">confidence</div>
        </div>
      </div>

      {/* Confidence bar */}
      <div className="h-2 bg-zinc-800 rounded-full overflow-hidden mb-5">
        <div
          className={`h-full ${config.barColor} rounded-full transition-all duration-700 ease-out`}
          style={{ width: `${prediction.confidence * 100}%` }}
        />
      </div>

      {/* Probability distribution / Regression outputs */}
      {prediction.task === 'respiratory' ? (
        <div className="grid grid-cols-3 gap-3">
          <div className="text-center">
            <div className="text-[11px] text-zinc-500 mb-1">Resp Rate</div>
            <div className="text-lg font-bold text-cyan-400">
              {prediction.probabilities?.respiratory_rate?.toFixed(1) ?? '—'}
            </div>
            <div className="text-[10px] text-zinc-600">breaths/min</div>
          </div>
          <div className="text-center">
            <div className="text-[11px] text-zinc-500 mb-1">Risk Score</div>
            <div className="h-1.5 bg-zinc-800 rounded-full overflow-hidden mb-1 mt-2">
              <div
                className="h-full bg-orange-500 rounded-full transition-all duration-500"
                style={{ width: `${(prediction.probabilities?.risk_score ?? 0) * 100}%` }}
              />
            </div>
            <div className="text-xs text-zinc-400 font-medium">
              {((prediction.probabilities?.risk_score ?? 0) * 100).toFixed(0)}%
            </div>
          </div>
          <div className="text-center">
            <div className="text-[11px] text-zinc-500 mb-1">Pred. Std</div>
            <div className="text-lg font-bold text-zinc-400">
              ±{prediction.probabilities?.prediction_std?.toFixed(2) ?? '—'}
            </div>
            <div className="text-[10px] text-zinc-600">bpm</div>
          </div>
        </div>
      ) : (
        <div className="grid grid-cols-3 gap-3">
          {Object.entries(prediction.probabilities || {}).map(([state, prob]) => (
            <div key={state} className="text-center">
              <div className="text-[11px] text-zinc-500 capitalize mb-1">{state}</div>
              <div className="h-1.5 bg-zinc-800 rounded-full overflow-hidden mb-1">
                <div
                  className={`h-full ${PROB_COLORS[state] || 'bg-zinc-600'} rounded-full transition-all duration-500`}
                  style={{ width: `${prob * 100}%` }}
                />
              </div>
              <div className="text-xs text-zinc-400 font-medium">{Math.round(prob * 100)}%</div>
            </div>
          ))}
        </div>
      )}

      {/* Ground truth comparison + latency */}
      <div className="flex items-center justify-between mt-4 pt-4 border-t border-zinc-700/50">
        <div className="flex items-center gap-2 text-xs">
          <span className="text-zinc-500">Ground truth:</span>
          <span className={`font-medium capitalize ${
            isCorrect ? 'text-emerald-400' : 'text-red-400'
          }`}>
            {prediction.ground_truth || '—'}
          </span>
          <span className={isCorrect ? 'text-emerald-400' : 'text-red-400'}>
            {isCorrect ? '✓' : '✗'}
          </span>
        </div>
        <div className="text-xs text-zinc-500">
          {prediction.latency_ms ? `${Math.round(prediction.latency_ms)}ms` : ''}
          {prediction.window_idx !== undefined && (
            <span className="ml-2">
              Window {prediction.window_idx + 1}
              {prediction.total_windows ? `/${prediction.total_windows}` : ''}
            </span>
          )}
        </div>
      </div>
    </div>
  )
}
