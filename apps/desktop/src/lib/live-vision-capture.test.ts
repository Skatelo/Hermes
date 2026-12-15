// @vitest-environment jsdom
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { createLiveVisionCapture, isCaptureCancellation, scaleToMax } from './live-vision-capture'

class FakeTrack {
  stopped = false
  private readonly ended = new Set<() => void>()

  addEventListener(type: string, listener: () => void): void {
    if (type === 'ended') {
      this.ended.add(listener)
    }
  }

  stop(): void {
    this.stopped = true
  }

  end(): void {
    for (const listener of this.ended) {
      listener()
    }
  }
}

function fakeStream(tracks: FakeTrack[] = [new FakeTrack()]) {
  return { getTracks: () => tracks, getVideoTracks: () => tracks } as unknown as MediaStream
}

function capture(onFrame = vi.fn(), onClear = vi.fn(), onError = vi.fn()) {
  return {
    capture: createLiveVisionCapture({ intervalMs: 1000, onClear, onError, onFrame }),
    onClear,
    onError,
    onFrame
  }
}

beforeEach(() => {
  vi.useFakeTimers()
  Object.defineProperty(HTMLVideoElement.prototype, 'videoWidth', { configurable: true, get: () => 1280 })
  Object.defineProperty(HTMLVideoElement.prototype, 'videoHeight', { configurable: true, get: () => 720 })
  vi.spyOn(HTMLMediaElement.prototype, 'play').mockResolvedValue(undefined)
  vi.spyOn(HTMLMediaElement.prototype, 'pause').mockImplementation(() => undefined)
  vi.spyOn(HTMLCanvasElement.prototype, 'getContext').mockReturnValue({
    drawImage: vi.fn()
  } as unknown as CanvasRenderingContext2D)
  vi.spyOn(HTMLCanvasElement.prototype, 'toDataURL').mockReturnValue('data:image/jpeg;base64,FRAME')
})

afterEach(() => {
  vi.useRealTimers()
  vi.restoreAllMocks()
  Reflect.deleteProperty(navigator, 'mediaDevices')
})

describe('live vision capture', () => {
  it('scales into the max dimension keeping aspect ratio', () => {
    expect(scaleToMax(1280, 720, 1024)).toEqual({ height: 576, width: 1024 })
    expect(scaleToMax(640, 480, 1024)).toEqual({ height: 480, width: 640 })
  })

  it('opens the camera, samples frames on the interval and clears on stop', async () => {
    const track = new FakeTrack()
    const getUserMedia = vi.fn(async () => fakeStream([track]))
    Object.defineProperty(navigator, 'mediaDevices', {
      configurable: true,
      value: { getUserMedia, getDisplayMedia: vi.fn() }
    })
    const rig = capture()

    await expect(rig.capture.startCamera()).resolves.toBe(true)
    expect(getUserMedia).toHaveBeenCalledWith({
      audio: false,
      video: { facingMode: 'user', height: { ideal: 720 }, width: { ideal: 1280 } }
    })
    expect(rig.capture.active('camera')).toBe(true)
    document.querySelector('video')?.dispatchEvent(new Event('loadedmetadata'))
    expect(rig.onFrame).toHaveBeenCalledTimes(1)
    vi.advanceTimersByTime(2000)
    expect(rig.onFrame).toHaveBeenCalledTimes(3)
    expect(rig.onFrame).toHaveBeenLastCalledWith('camera', 'data:image/jpeg;base64,FRAME', 'image/jpeg')

    rig.capture.stop('camera')
    expect(track.stopped).toBe(true)
    expect(rig.onClear).toHaveBeenCalledWith('camera')
    expect(rig.capture.active('camera')).toBe(false)
    vi.advanceTimersByTime(2000)
    expect(rig.onFrame).toHaveBeenCalledTimes(3)
  })

  it('cleans up when the OS ends the screen-share track', async () => {
    const track = new FakeTrack()
    Object.defineProperty(navigator, 'mediaDevices', {
      configurable: true,
      value: { getDisplayMedia: vi.fn(async () => fakeStream([track])), getUserMedia: vi.fn() }
    })
    const rig = capture()

    await rig.capture.startScreen()
    document.querySelector('video')?.dispatchEvent(new Event('loadedmetadata'))
    expect(rig.capture.active('screen')).toBe(true)
    track.end()
    expect(rig.capture.active('screen')).toBe(false)
    expect(rig.onClear).toHaveBeenCalledWith('screen')
  })

  it('stopAll releases every active source exactly once', async () => {
    const camera = new FakeTrack()
    const screen = new FakeTrack()
    Object.defineProperty(navigator, 'mediaDevices', {
      configurable: true,
      value: { getDisplayMedia: vi.fn(async () => fakeStream([screen])), getUserMedia: vi.fn(async () => fakeStream([camera])) }
    })
    const rig = capture()

    await rig.capture.startCamera()
    await rig.capture.startScreen()
    rig.capture.stopAll()
    expect(camera.stopped && screen.stopped).toBe(true)
    expect(rig.onClear).toHaveBeenCalledWith('camera')
    expect(rig.onClear).toHaveBeenCalledWith('screen')
    rig.capture.stopAll()
    expect(rig.onClear).toHaveBeenCalledTimes(2)
  })

  it('reports denied or missing captures non-fatally and stays inactive', async () => {
    const denied = Object.assign(new Error('denied'), { name: 'NotAllowedError' })
    Object.defineProperty(navigator, 'mediaDevices', {
      configurable: true,
      value: { getUserMedia: vi.fn(async () => Promise.reject(denied)), getDisplayMedia: vi.fn() }
    })
    const rig = capture()

    await expect(rig.capture.startCamera()).resolves.toBe(false)
    expect(rig.capture.active('camera')).toBe(false)
    expect(rig.onError).toHaveBeenCalledWith('camera', denied)
    expect(isCaptureCancellation(denied)).toBe(true)
  })

  it('releases a stream that resolves after the call was stopped while the picker was open', async () => {
    const track = new FakeTrack()
    let resolveOpen: (stream: MediaStream) => void = () => undefined
    const pending = new Promise<MediaStream>(resolve => (resolveOpen = resolve))
    Object.defineProperty(navigator, 'mediaDevices', {
      configurable: true,
      value: { getDisplayMedia: vi.fn(() => pending), getUserMedia: vi.fn() }
    })
    const rig = capture()

    const started = rig.capture.startScreen()
    rig.capture.stop('screen')
    resolveOpen(fakeStream([track]))
    await expect(started).resolves.toBe(false)
    expect(track.stopped).toBe(true)
    expect(rig.capture.active('screen')).toBe(false)
    expect(rig.onFrame).not.toHaveBeenCalled()
    expect(rig.onClear).not.toHaveBeenCalled()
  })

})
