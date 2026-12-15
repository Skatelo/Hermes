import { describe, expect, it, vi } from 'vitest'

import { installDisplayMediaHandler, primaryScreen } from './display-media-handler'

type Callback = (streams: { video?: { id: string } } | Record<string, never>) => void

function install(getSources: (options: { types: ['screen'] }) => Promise<Array<{ id: string }>>) {
  let handler: ((request: unknown, callback: Callback) => void) | undefined
  const session = {
    setDisplayMediaRequestHandler: vi.fn(
      (next: (request: unknown, callback: Callback) => void) => (handler = next)
    )
  }

  installDisplayMediaHandler(
    session as unknown as Parameters<typeof installDisplayMediaHandler>[0],
    getSources as unknown as Parameters<typeof installDisplayMediaHandler>[1]
  )

  return {
    request: () => {
      const callback = vi.fn<Callback>()
      handler!({}, callback)

      return callback
    }
  }
}

describe('display media handler', () => {
  it('picks the primary screen, else the first source', () => {
    expect(primaryScreen([{ id: 'window:1' }, { id: 'screen:2' }])?.id).toBe('screen:2')
    expect(primaryScreen([{ id: 'window:1' }])?.id).toBe('window:1')
    expect(primaryScreen([])).toBeUndefined()
  })

  it('grants the primary screen as video and asks for the system picker', async () => {
    const getSources = vi.fn(async () => [{ id: 'screen:1' }, { id: 'screen:2' }])
    const { request } = install(getSources)
    const callback = request()

    await vi.waitFor(() => expect(callback).toHaveBeenCalledWith({ video: { id: 'screen:1' } }))
    expect(getSources).toHaveBeenCalledWith({ types: ['screen'] })
  })

  it('answers an empty grant when no screen is available or the lookup throws', async () => {
    const empty = install(async () => [])
    const emptyCallback = empty.request()
    await vi.waitFor(() => expect(emptyCallback).toHaveBeenCalledWith({}))

    const failing = install(async () => {
      throw new Error('no capturer')
    })
    const failingCallback = failing.request()
    await vi.waitFor(() => expect(failingCallback).toHaveBeenCalledWith({}))
  })

  it('asks Chromium for the native picker', () => {
    const handlers: Array<{ details?: { useSystemPicker?: boolean } }> = []
    const session = {
      setDisplayMediaRequestHandler: vi.fn(
        (_handler: unknown, details?: { useSystemPicker?: boolean }) => handlers.push({ details })
      )
    }
    installDisplayMediaHandler(
      session as unknown as Parameters<typeof installDisplayMediaHandler>[0],
      (async () => []) as unknown as Parameters<typeof installDisplayMediaHandler>[1]
    )
    expect(handlers[0]?.details).toEqual({ useSystemPicker: true })
  })
})
