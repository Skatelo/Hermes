/**
 * Native screen picker for Desktop Live screen sharing.
 *
 * `getDisplayMedia()` in Electron needs `session.setDisplayMediaRequestHandler`;
 * the shared permission policy alone only covers camera/microphone. The OS picker
 * (`useSystemPicker`) is preferred where Chromium supports it; the callback is the
 * fallback (and Linux path) and grants the primary screen, video only (no loopback
 * audio: the call already holds the microphone/speaker).
 */

import type { DesktopCapturerSource, Session } from 'electron'

export function primaryScreen<T extends { id: string }>(sources: readonly T[]): T | undefined {
  return sources.find(source => source.id.startsWith('screen:')) ?? sources[0]
}

export function installDisplayMediaHandler<S extends Pick<Session, 'setDisplayMediaRequestHandler'>>(
  session: S,
  getSources: (options: { types: ['screen'] }) => Promise<readonly DesktopCapturerSource[]>
): S {
  session.setDisplayMediaRequestHandler(
    async (_request, callback) => {
      try {
        const source = primaryScreen(await getSources({ types: ['screen'] }))
        callback(source ? { video: source } : {})
      } catch {
        callback({})
      }
    },
    { useSystemPicker: true }
  )

  return session
}
