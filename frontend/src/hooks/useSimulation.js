import { useState, useRef, useCallback } from 'react'

export function useSimulation() {
  const [isConnected, setIsConnected] = useState(false)
  const [isRunning, setIsRunning] = useState(false)
  const wsRef = useRef(null)
  const onMessageRef = useRef(null)

  const start = useCallback((config, onMessage) => {
    onMessageRef.current = onMessage
    const protocol = window.location.protocol === 'https:' ? 'wss' : 'ws'
    const ws = new WebSocket(`${protocol}://${window.location.host}/ws/simulate`)
    wsRef.current = ws

    ws.onopen = () => {
      setIsConnected(true)
      setIsRunning(true)
      ws.send(JSON.stringify({
        action: 'start',
        subject: config.subject,
        max_windows: config.max_windows,
        delay_seconds: config.delay_seconds,
      }))
    }

    ws.onmessage = (event) => {
      const data = JSON.parse(event.data)
      onMessageRef.current?.(data)

      if (data.type === 'session_end') {
        setIsRunning(false)
      }
    }

    ws.onerror = () => {
      setIsConnected(false)
      setIsRunning(false)
    }

    ws.onclose = () => {
      setIsConnected(false)
      setIsRunning(false)
    }
  }, [])

  const stop = useCallback(() => {
    if (wsRef.current?.readyState === WebSocket.OPEN) {
      wsRef.current.send(JSON.stringify({ action: 'stop' }))
    }
  }, [])

  return { start, stop, isConnected, isRunning }
}
