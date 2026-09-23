import { act, renderHook } from '@testing-library/react'
import { afterEach, expect, it, vi } from 'vitest'
import type { MicRecording } from './use-mic-recorder'

const mocks = vi.hoisted(() => ({
  start: vi.fn(async () => undefined),
  stop: vi.fn(async (): Promise<MicRecording | null> => null)
}))

vi.mock('@/i18n', () => ({ useI18n: () => ({ t: { notifications: { voice: {} } } }) }))
vi.mock('@/store/notifications', () => ({ notify: vi.fn(), notifyError: vi.fn() }))
vi.mock('./use-mic-recorder', () => ({
  useMicRecorder: () => ({
    handle: { start: mocks.start, stop: mocks.stop },
    level: 0,
    recording: false
  })
}))

import { useVoiceRecorder } from './use-voice-recorder'

afterEach(() => {
  vi.useRealTimers()
  mocks.start.mockClear()
  mocks.stop.mockClear()
})

it('honours the configured two-hour recording duration instead of stopping at ten minutes', async () => {
  vi.useFakeTimers()
  const timeout = vi.spyOn(window, 'setTimeout')
  const { result, unmount } = renderHook(() =>
    useVoiceRecorder({
      maxRecordingSeconds: 7200,
      onTranscribeAudio: async () => 'test',
      focusInput: vi.fn(),
      onTranscript: vi.fn()
    })
  )

  await act(async () => { result.current.dictate() })
  expect(mocks.start).toHaveBeenCalledOnce()
  expect(timeout).toHaveBeenCalledWith(expect.any(Function), 7200 * 1000)
  unmount()
  timeout.mockRestore()
})

it('passes the recorder’s actual duration to the CPU transcription request', async () => {
  vi.useFakeTimers()
  const timeout = vi.spyOn(window, 'setTimeout')
  const audio = new Blob(['recording'], { type: 'audio/webm' })
  mocks.stop.mockResolvedValueOnce({ audio, durationMs: 7_200_000, heardSpeech: true })
  const onTranscribeAudio = vi.fn(async () => 'words')
  const { result, unmount } = renderHook(() =>
    useVoiceRecorder({ maxRecordingSeconds: 7200, onTranscribeAudio, focusInput: vi.fn(), onTranscript: vi.fn() })
  )
  await act(async () => { result.current.dictate() })
  const callback = timeout.mock.calls.find(([, delay]) => delay === 7_200_000)?.[0]
  expect(callback).toBeDefined()
  await act(async () => { (callback as () => void)() })
  expect(onTranscribeAudio).toHaveBeenCalledWith(audio, 7_200_000)
  unmount()
  timeout.mockRestore()
})
