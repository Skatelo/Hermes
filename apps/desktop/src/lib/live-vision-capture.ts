/**
 * Camera / screen capture for full-duplex Live voice conversations.
 *
 * One lightweight session per call: each source owns a hidden `<video>` playing its
 * MediaStream and a `<canvas>` that emits a downscaled JPEG frame every ~1.8 s to
 * `onFrame`. The voice bridge's `look_at_view` tool then reads the newest frame on
 * demand; frames are never stored in React state, so sampling never re-renders.
 *
 * The OS/browser "Stop sharing" control ends the track: the `ended` listener
 * tears the source down and calls `onClear` so the live transport drops its frame
 * too. Capture failures (denied, cancelled, no device) are non-fatal: the call
 * keeps running and only that source stays off.
 */

export type ViewSource = 'camera' | 'screen'

export interface LiveVisionCaptureOptions {
  /** Frame cadence in ms (default 1800 ms). */
  intervalMs?: number
  /** Longest side of the emitted JPEG in px (default 1024). */
  maxDimension?: number
  /** JPEG quality (default 0.72). */
  quality?: number
  onFrame: (source: ViewSource, image: string, mimeType: 'image/jpeg') => void
  onClear: (source: ViewSource) => void
  /** A capture attempt failed before starting (denied, cancelled, no device). */
  onError?: (source: ViewSource, error: unknown) => void
}

export interface LiveVisionCapture {
  startCamera(): Promise<boolean>
  startScreen(): Promise<boolean>
  stop(source: ViewSource): void
  stopAll(): void
  active(source: ViewSource): boolean
}

interface ActiveSource {
  canvas: HTMLCanvasElement
  stream: MediaStream
  timer: number
  video: HTMLVideoElement
}

/** Fit (width, height) inside a maxDimension square, keeping aspect ratio. */
export function scaleToMax(width: number, height: number, maxDimension: number): { height: number; width: number } {
  const longest = Math.max(width, height)

  if (longest <= maxDimension || longest <= 0) {
    return { height, width }
  }

  const scale = maxDimension / longest

  return { height: Math.max(1, Math.round(height * scale)), width: Math.max(1, Math.round(width * scale)) }
}

function cancellation(error: unknown): boolean {
  const name = (error as { name?: string } | null)?.name

  return name === 'AbortError' || name === 'NotAllowedError' || name === 'NotFoundError'
}

export function createLiveVisionCapture(options: LiveVisionCaptureOptions): LiveVisionCapture {
  const intervalMs = options.intervalMs ?? 1800
  const maxDimension = options.maxDimension ?? 1024
  const quality = options.quality ?? 0.72
  const active = new Map<ViewSource, ActiveSource>()
  // Bumped by stop(): an open() that resolves after a stop must not activate (leaks the camera LED).
  const generation = new Map<ViewSource, number>()

  const sample = (source: ViewSource): void => {
    const entry = active.get(source)

    if (!entry) {
      return
    }

    const width = entry.video.videoWidth
    const height = entry.video.videoHeight

    if (!width || !height) {
      return
    }

    const size = scaleToMax(width, height, maxDimension)
    entry.canvas.width = size.width
    entry.canvas.height = size.height
    const context = entry.canvas.getContext('2d')

    if (!context) {
      return
    }

    try {
      context.drawImage(entry.video, 0, 0, size.width, size.height)
      const image = entry.canvas.toDataURL('image/jpeg', quality)

      if (image.startsWith('data:image/jpeg')) {
        options.onFrame(source, image, 'image/jpeg')
      }
    } catch (error) {
      options.onError?.(source, error)
      stop(source)
    }
  }

  const stop = (source: ViewSource): void => {
    generation.set(source, (generation.get(source) ?? 0) + 1)
    const entry = active.get(source)

    if (!entry) {
      return
    }

    active.delete(source)
    window.clearInterval(entry.timer)
    try {
      entry.video.pause()
    } catch {
      // jsdom / detached elements may not implement pause
    }
    entry.video.srcObject = null

    for (const track of entry.stream.getTracks()) {
      track.stop()
    }

    options.onClear(source)
  }

  const start = async (source: ViewSource, open: () => Promise<MediaStream>): Promise<boolean> => {
    if (active.has(source)) {
      return true
    }

    if (!navigator.mediaDevices) {
      options.onError?.(source, new DOMException('Media capture is unavailable here', 'NotSupportedError'))

      return false
    }

    const opening = generation.get(source) ?? 0
    let stream: MediaStream

    try {
      stream = await open()
    } catch (error) {
      if ((generation.get(source) ?? 0) === opening) {
        options.onError?.(source, error)
      }

      return false
    }

    if ((generation.get(source) ?? 0) !== opening) {
      // The call ended / the user pressed stop while the picker was open: release the device.
      for (const track of stream.getTracks()) {
        track.stop()
      }

      return false
    }

    const video = document.createElement('video')
    video.autoplay = true
    video.muted = true
    video.playsInline = true
    video.srcObject = stream
    const entry: ActiveSource = {
      canvas: document.createElement('canvas'),
      stream,
      timer: 0,
      video
    }
    active.set(source, entry)

    for (const track of stream.getVideoTracks?.() ?? []) {
      track.addEventListener('ended', () => {
        // The OS/browser "Stop sharing" bar ends the track: drop the source and tell the call.
        if (active.get(source) === entry) {
          stop(source)
        }
      })
    }

    let started = false
    const begin = (): void => {
      if (started || active.get(source) !== entry) {
        return
      }

      started = true
      video.play().catch(() => undefined)
      sample(source)
      entry.timer = window.setInterval(() => sample(source), intervalMs)
    }

    // Start the cadence now; sample() skips until videoWidth/videoHeight are known (metadata).
    video.addEventListener('loadedmetadata', () => sample(source), { once: true })
    begin()

    return true
  }

  const stopAll = (): void => {
    for (const source of ['camera', 'screen'] as const) {
      stop(source)
    }
  }

  return {
    active: source => active.has(source),
    startCamera: () =>
      start('camera', () =>
        navigator.mediaDevices.getUserMedia({
          audio: false,
          video: { facingMode: 'user', height: { ideal: 720 }, width: { ideal: 1280 } }
        })
      ),
    startScreen: () =>
      start('screen', () =>
        navigator.mediaDevices.getDisplayMedia({ audio: false, video: { frameRate: { ideal: 2, max: 5 } } })
      ),
    stop,
    stopAll
  }
}

/** Whether a failed capture was the user cancelling / denying (no error toast needed). */
export function isCaptureCancellation(error: unknown): boolean {
  return cancellation(error)
}
