import { BarChart3 } from 'lucide-react'

const FEATURE_LABELS = {
  hr_mean: 'Heart Rate (mean)',
  hr_std: 'Heart Rate (std)',
  rmssd: 'RMSSD',
  sdnn: 'SDNN',
  pnn50: 'pNN50',
  rr_mean: 'RR Interval (mean)',
  eda_mean: 'EDA (mean)',
  eda_std: 'EDA (std)',
  eda_range: 'EDA (range)',
  scr_count: 'SCR Count',
  eda_slope: 'EDA Slope',
  resp_rate: 'Resp Rate',
  resp_depth_mean: 'Resp Depth',
  resp_depth_std: 'Resp Depth (std)',
  resp_std: 'Resp (std)',
  temp_mean: 'Temperature (mean)',
  temp_std: 'Temperature (std)',
  temp_slope: 'Temp Slope',
  emg_rms: 'EMG (RMS)',
  emg_mean_abs: 'EMG (abs)',
  emg_std: 'EMG (std)',
  emg_zcr: 'EMG (ZCR)',
  acc_mean: 'Accelerometer (mean)',
  acc_std: 'Accelerometer (std)',
  acc_range: 'Accelerometer (range)',
  acc_kurtosis: 'Accelerometer (kurt)',
  acc_skew: 'Accelerometer (skew)',
}

function getBarProps(zScore) {
  const abs = Math.abs(zScore)
  const maxWidth = 45
  const width = Math.min(abs / 3 * maxWidth, maxWidth)

  let color
  if (abs >= 2) color = zScore > 0 ? 'bg-red-500' : 'bg-blue-500'
  else if (abs >= 1) color = zScore > 0 ? 'bg-red-400/70' : 'bg-blue-400/70'
  else color = 'bg-zinc-600'

  return { width, color, direction: zScore >= 0 ? 'right' : 'left' }
}

function getInterpretation(zScore) {
  const abs = Math.abs(zScore)
  if (abs >= 2) return zScore > 0 ? 'strongly elevated' : 'strongly reduced'
  if (abs >= 1) return zScore > 0 ? 'elevated' : 'reduced'
  return 'normal'
}

export default function Features({ features }) {
  if (!features || features.length === 0) return null

  return (
    <div className="animate-fade-in rounded-xl border border-zinc-800 bg-zinc-900 p-6">
      <div className="flex items-center gap-2 mb-4">
        <BarChart3 className="w-3.5 h-3.5 text-zinc-500" />
        <span className="text-[11px] uppercase tracking-wider text-zinc-500 font-medium">
          Top Contributing Features
        </span>
      </div>

      <div className="space-y-3">
        {features.map((f, i) => {
          const bar = getBarProps(f.z_score)
          const label = FEATURE_LABELS[f.feature] || f.feature

          return (
            <div key={i} className="group">
              <div className="flex items-center justify-between mb-1">
                <span className="text-xs text-zinc-300 font-medium">{label}</span>
                <span className="text-[11px] text-zinc-500">
                  z = {f.z_score > 0 ? '+' : ''}{f.z_score.toFixed(2)}
                  <span className="ml-1.5 text-zinc-600">({getInterpretation(f.z_score)})</span>
                </span>
              </div>
              {/* Z-score bar centered at zero */}
              <div className="relative h-2 bg-zinc-800 rounded-full overflow-hidden">
                <div className="absolute left-1/2 top-0 w-px h-full bg-zinc-700" />
                {bar.direction === 'right' ? (
                  <div
                    className={`absolute left-1/2 top-0 h-full ${bar.color} rounded-r-full transition-all duration-500`}
                    style={{ width: `${bar.width}%` }}
                  />
                ) : (
                  <div
                    className={`absolute top-0 h-full ${bar.color} rounded-l-full transition-all duration-500`}
                    style={{ width: `${bar.width}%`, right: '50%' }}
                  />
                )}
              </div>
            </div>
          )
        })}
      </div>
    </div>
  )
}
