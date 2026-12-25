import { describe, expect, it } from 'vitest'

import { graftRefreshedTailOntoBackfill } from '@/app/chat/transcript-backfill'
import type { ChatMessage } from '@/lib/chat-messages'

/**
 * Settled assistant bubbles with `rowId === undefined` (from compacted-turn
 * skipped hydrates or delegation wakes without a `user-${submission_id}`
 * lead-in) must be retired once the refreshed tail holds rows newer than the
 * window's newest stored row. Without the fix, these bubbles stay pinned in
 * `previousTrailing` below all newer stored rows on every refresh.
 *
 * Genuinely in-flight streaming bubbles (`pending: true`) and bubbles from
 * incomplete turns (`persistedTurn.complete === false`) MUST still survive.
 *
 * To reach mergeOverlappingTail (not the prefixIsEarlier or pageCoversWindow
 * branches), the previous transcript needs a row before the anchor whose rowId
 * is >= the anchor's rowId (forcing prefixIsEarlier false). That row may be
 * dropped by the pre-existing noLongerStored filter, which is fine â€” the test
 * only asserts on the stale bubble and the page's rows.
 */

const user = (id: string, rowId?: number): ChatMessage => ({
  id,
  role: 'user',
  parts: [{ type: 'text', text: id }],
  ...(rowId !== undefined ? { rowId } : {})
})

const assistant = (id: string, rowId?: number, extra?: Partial<ChatMessage>): ChatMessage => ({
  id,
  role: 'assistant',
  parts: [{ type: 'text', text: id }],
  ...(rowId !== undefined ? { rowId } : {}),
  ...extra
})

describe('stale settled rowId === undefined assistant bubbles', () => {
  it('is retired when the refreshed tail holds rows newer than the window', () => {
    // "glued-late" (rowId 20) forces prefixIsEarlier false. Page rows go to 25,
    // newer than the window's newest stored row. The stale bubble is retired.
    const previous: ChatMessage[] = [
      user('glued-late', 20),
      user('prompt1', 10),
      assistant('reply1', 11),
      assistant('delegation-wake') // settled, rowId undefined â€” the stale bubble
    ]

    const refreshed: ChatMessage[] = [
      user('prompt1', 10),
      assistant('reply1', 11),
      user('prompt2', 22),
      assistant('reply2', 25)
    ]

    const merged = graftRefreshedTailOntoBackfill(refreshed, previous)

    // The stale bubble is gone.
    expect(merged.find(message => message.id === 'delegation-wake')).toBeUndefined()

    // The page's rows survive.
    const ids = merged.map(message => message.id)
    expect(ids).toContain('prompt1')
    expect(ids).toContain('reply1')
    expect(ids).toContain('prompt2')
    expect(ids).toContain('reply2')
  })

  it('is retired for a compacted-turn skip whose settled bubble trails the window', () => {
    const previous: ChatMessage[] = [
      user('glued-late', 30),
      user('prompt-a', 10),
      assistant('answer-a', 11),
      user('prompt-b', 12),
      assistant('answer-b', 13),
      // Auto-compacted turn: live bubble settled but post-turn hydrate was
      // skipped (compactedTurnRef), so no rowId was ever bound.
      assistant('compacted-skip')
    ]

    const refreshed: ChatMessage[] = [
      user('prompt-a', 10),
      assistant('answer-a', 11),
      user('prompt-b', 12),
      assistant('answer-b', 13),
      user('prompt-c', 31),
      assistant('answer-c', 32)
    ]

    const merged = graftRefreshedTailOntoBackfill(refreshed, previous)

    expect(merged.find(message => message.id === 'compacted-skip')).toBeUndefined()

    const ids = merged.map(message => message.id)
    expect(ids).toContain('prompt-a')
    expect(ids).toContain('answer-a')
    expect(ids).toContain('prompt-b')
    expect(ids).toContain('answer-b')
    expect(ids).toContain('prompt-c')
    expect(ids).toContain('answer-c')
  })

  it('is PRESERVED when the refreshed tail has no rows newer than the window', () => {
    const previous: ChatMessage[] = [
      user('glued-late', 30),
      user('prompt1', 10),
      assistant('reply1', 11),
      assistant('delegation-wake') // settled, rowId undefined
    ]

    // The refreshed tail only holds rows up to 11 â€” nothing newer than the
    // window's newest stored row (30). The stale bubble has no superseding rows.
    const refreshed: ChatMessage[] = [
      user('prompt1', 10),
      assistant('reply1', 11)
    ]

    const merged = graftRefreshedTailOntoBackfill(refreshed, previous)

    // The bubble survives: no newer rows to supersede it.
    expect(merged.find(message => message.id === 'delegation-wake')).toBeDefined()
  })

  it('is PRESERVED when the turn receipt is incomplete (complete false)', () => {
    // A receipt with complete: false means the turn's answer was never stored.
    // The bubble is the only copy and must stay even when the page has newer rows.
    const previous: ChatMessage[] = [
      user('glued-late', 30),
      user('prompt1', 10),
      assistant('reply1', 11),
      assistant('unstored-answer', undefined, {
        persistedTurn: { row_ids: [10, 11], complete: false, user_row_id: 10 }
      })
    ]

    const refreshed: ChatMessage[] = [
      user('prompt1', 10),
      assistant('reply1', 11),
      user('prompt2', 31),
      assistant('reply2', 32)
    ]

    const merged = graftRefreshedTailOntoBackfill(refreshed, previous)

    // The bubble survives: the receipt says the turn is incomplete.
    expect(merged.find(message => message.id === 'unstored-answer')).toBeDefined()
  })
})

describe('genuinely pending in-flight streaming bubbles', () => {
  it('are preserved when the refreshed tail holds newer stored rows', () => {
    const previous: ChatMessage[] = [
      user('glued-late', 30),
      user('prompt1', 10),
      assistant('reply1', 11),
      // A live turn still streaming: pending=true, rowId undefined.
      assistant('live-stream', undefined, { pending: true })
    ]

    const refreshed: ChatMessage[] = [
      user('prompt1', 10),
      assistant('reply1', 11),
      user('prompt2', 31),
      assistant('reply2', 32)
    ]

    const merged = graftRefreshedTailOntoBackfill(refreshed, previous)

    // The pending bubble is NOT retired â€” it is still in flight.
    expect(merged.find(message => message.id === 'live-stream')).toBeDefined()
  })

  it('are preserved alongside an interim bubble', () => {
    const previous: ChatMessage[] = [
      user('glued-late', 30),
      user('prompt1', 10),
      assistant('reply1', 11),
      assistant('interim-note', undefined, { interim: true }),
      assistant('live-stream', undefined, { pending: true })
    ]

    const refreshed: ChatMessage[] = [
      user('prompt1', 10),
      assistant('reply1', 11),
      user('prompt2', 31),
      assistant('reply2', 32)
    ]

    const merged = graftRefreshedTailOntoBackfill(refreshed, previous)

    // Both the interim and the pending bubble survive.
    expect(merged.find(message => message.id === 'interim-note')).toBeDefined()
    expect(merged.find(message => message.id === 'live-stream')).toBeDefined()
  })
})

describe('multi-bubble compacted turn [interim, settled final]', () => {
  it('retires the ENTIRE trailing run including the preceding interim narration', () => {
    // A compacted turn with interim narration + settled final: both have
    // rowId undefined and no user message in trailing. When the page holds
    // newer rows, the entire run is retired (not just the last bubble).
    const previous: ChatMessage[] = [
      user('glued-late', 30),
      user('prompt1', 10),
      assistant('reply1', 11),
      assistant('compacted-interim', undefined, { interim: true }),
      assistant('compacted-final') // settled final, rowId undefined
    ]

    const refreshed: ChatMessage[] = [
      user('prompt1', 10),
      assistant('reply1', 11),
      user('prompt2', 31),
      assistant('reply2', 32)
    ]

    const merged = graftRefreshedTailOntoBackfill(refreshed, previous)

    // Both the interim and the final are retired.
    expect(merged.find(message => message.id === 'compacted-interim')).toBeUndefined()
    expect(merged.find(message => message.id === 'compacted-final')).toBeUndefined()

    // The page's rows survive.
    const ids = merged.map(message => message.id)
    expect(ids).toContain('prompt1')
    expect(ids).toContain('reply1')
    expect(ids).toContain('prompt2')
    expect(ids).toContain('reply2')
  })

  it('preserves the run when a pending bubble makes it a genuinely live turn', () => {
    // [interim, pending] is a genuinely live turn â€” trailing.some(pending) is
    // true, so the retirement guard does not fire.
    const previous: ChatMessage[] = [
      user('glued-late', 30),
      user('prompt1', 10),
      assistant('reply1', 11),
      assistant('live-interim', undefined, { interim: true }),
      assistant('live-final', undefined, { pending: true })
    ]

    const refreshed: ChatMessage[] = [
      user('prompt1', 10),
      assistant('reply1', 11),
      user('prompt2', 31),
      assistant('reply2', 32)
    ]

    const merged = graftRefreshedTailOntoBackfill(refreshed, previous)

    // Both survive: the turn is still live.
    expect(merged.find(message => message.id === 'live-interim')).toBeDefined()
    expect(merged.find(message => message.id === 'live-final')).toBeDefined()
  })

  it('preserves a #162028 parked clarify row even when the refreshed tail holds newer rows without a new user turn', () => {
    const previous: ChatMessage[] = [
      user('glued-late', 746),
      user('prompt1', 662),
      assistant('reply1', 700),
      {
        id: 'clarify-1',
        role: 'assistant',
        parts: [{ type: 'text', text: 'Which file should I edit?' }]
      }
    ]

    const refreshed: ChatMessage[] = [
      user('prompt1', 662),
      assistant('reply1', 700),
      assistant('next', 747)
    ]

    const merged = graftRefreshedTailOntoBackfill(refreshed, previous)

    expect(merged.at(-1)?.id).toBe('clarify-1')
  })
})