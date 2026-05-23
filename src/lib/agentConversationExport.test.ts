import { describe, expect, it } from 'vitest'
import { strFromU8, unzipSync, zipSync } from 'fflate'
import { DEFAULT_PARAMS } from '../types'
import type { AgentConversation, StoredImage, TaskRecord } from '../types'
import {
  buildAgentConversationArchive,
  collectAgentConversationExportImageIds,
  getAgentConversationExportDisabledReason,
  sanitizeArchiveSegment,
} from './agentConversationExport'

const PNG_1X1 = 'data:image/png;base64,iVBORw0KGgo='

function conversation(overrides: Partial<AgentConversation> = {}): AgentConversation {
  return {
    id: 'conversation-a',
    title: '黄山油画景点',
    activeRoundId: 'round-2-active',
    createdAt: 1_000,
    updatedAt: 3_000,
    rounds: [
      {
        id: 'round-1',
        index: 1,
        parentRoundId: null,
        userMessageId: 'user-1',
        assistantMessageId: 'assistant-1',
        prompt: '生成黄山基准图',
        inputImageIds: ['input-a'],
        outputTaskIds: ['task-1'],
        status: 'done',
        error: null,
        createdAt: 1_000,
        finishedAt: 1_500,
      },
      {
        id: 'round-2-active',
        index: 2,
        parentRoundId: 'round-1',
        userMessageId: 'user-2',
        assistantMessageId: 'assistant-2',
        prompt: '拆分元素素材',
        inputImageIds: [],
        outputTaskIds: ['task-2'],
        status: 'done',
        error: null,
        createdAt: 2_000,
        finishedAt: 2_500,
      },
      {
        id: 'round-2-inactive',
        index: 2,
        parentRoundId: 'round-1',
        userMessageId: 'user-branch',
        assistantMessageId: 'assistant-branch',
        prompt: '隐藏分支',
        inputImageIds: [],
        outputTaskIds: ['task-branch'],
        status: 'done',
        error: null,
        createdAt: 2_100,
        finishedAt: 2_600,
      },
    ],
    messages: [
      { id: 'user-1', role: 'user', content: '为我生成黄山油画', roundId: 'round-1', inputImageIds: ['input-a'], createdAt: 1_000 },
      { id: 'assistant-1', role: 'assistant', content: '先生成基准图。', roundId: 'round-1', outputTaskIds: ['task-1'], createdAt: 1_500 },
      { id: 'user-2', role: 'user', content: '继续拆分元素', roundId: 'round-2-active', createdAt: 2_000 },
      { id: 'assistant-2', role: 'assistant', content: '已生成素材。', roundId: 'round-2-active', outputTaskIds: ['task-2'], createdAt: 2_500 },
      { id: 'user-branch', role: 'user', content: '隐藏分支用户消息', roundId: 'round-2-inactive', createdAt: 2_100 },
      { id: 'assistant-branch', role: 'assistant', content: '隐藏分支输出', roundId: 'round-2-inactive', outputTaskIds: ['task-branch'], createdAt: 2_600 },
    ],
    ...overrides,
  }
}

function task(overrides: Partial<TaskRecord>): TaskRecord {
  return {
    id: 'task-a',
    prompt: '生成图片',
    params: { ...DEFAULT_PARAMS, size: '1664x944' },
    apiProvider: 'openai',
    apiProfileName: '默认',
    apiModel: 'gpt-5.5',
    inputImageIds: [],
    maskTargetImageId: null,
    maskImageId: null,
    outputImages: [],
    streamPartialImageIds: [],
    status: 'done',
    error: null,
    createdAt: 1,
    finishedAt: 2,
    elapsed: 1,
    sourceMode: 'agent',
    ...overrides,
  }
}

function image(id: string): StoredImage {
  return {
    id,
    dataUrl: PNG_1X1,
    source: id.startsWith('input') ? 'upload' : 'generated',
    createdAt: 1_000,
    width: 1,
    height: 1,
  }
}

describe('agent conversation archive export', () => {
  it('builds a readable active-path archive and excludes inactive branch tasks', () => {
    const convo = conversation()
    const tasks = [
      task({ id: 'task-1', agentConversationId: convo.id, agentRoundId: 'round-1', prompt: '黄山迎客松', outputImages: ['output-1'] }),
      task({ id: 'task-2', agentConversationId: convo.id, agentRoundId: 'round-2-active', prompt: '云海元素', outputImages: ['output-2'] }),
      task({ id: 'task-branch', agentConversationId: convo.id, agentRoundId: 'round-2-inactive', prompt: '隐藏图', outputImages: ['branch-output'] }),
    ]
    const bundle = buildAgentConversationArchive({
      conversation: convo,
      tasks,
      images: ['input-a', 'output-1', 'output-2', 'branch-output'].map(image),
      exportedAt: 1_770_000_000_000,
    })

    expect(bundle.manifest.scope).toBe('active-path')
    expect(bundle.manifest.activePathRoundIds).toEqual(['round-1', 'round-2-active'])
    expect(bundle.manifest.rounds.map((round) => round.id)).toEqual(['round-1', 'round-2-active'])
    expect(bundle.manifest.imageFiles.map((file) => file.imageId)).toEqual(['input-a', 'output-1', 'output-2'])
    expect(bundle.markdown).toContain('为我生成黄山油画')
    expect(bundle.markdown).toContain('已生成素材。')
    expect(bundle.markdown).not.toContain('隐藏分支')

    const zipped = zipSync(bundle.files)
    const unzipped = unzipSync(zipped)
    const markdown = strFromU8(unzipped['conversation.md'])
    const manifest = JSON.parse(strFromU8(unzipped['manifest.json']))
    expect(markdown).toContain('## 对话过程')
    expect(manifest.conversation.id).toBe('conversation-a')
    expect(Object.keys(unzipped).some((path) => path.startsWith('images/round-02-'))).toBe(true)
  })

  it('records missing images without aborting the archive', () => {
    const convo = conversation({ activeRoundId: 'round-1' })
    const tasks = [
      task({ id: 'task-1', agentConversationId: convo.id, agentRoundId: 'round-1', outputImages: ['output-1', 'missing-output'] }),
    ]
    const bundle = buildAgentConversationArchive({
      conversation: convo,
      tasks,
      images: [image('input-a'), image('output-1')],
      exportedAt: 1_770_000_000_000,
    })

    expect(bundle.missingImageIds).toEqual(['missing-output'])
    expect(bundle.manifest.imageCount).toBe(2)
    expect(bundle.files['manifest.json']).toBeTruthy()
    expect(bundle.files['conversation.md']).toBeTruthy()
  })

  it('collects only image ids referenced by the active path', () => {
    const convo = conversation()
    const tasks = [
      task({ id: 'task-1', agentConversationId: convo.id, agentRoundId: 'round-1', inputImageIds: ['input-a'], outputImages: ['output-1'] }),
      task({ id: 'task-2', agentConversationId: convo.id, agentRoundId: 'round-2-active', outputImages: ['output-2'] }),
      task({ id: 'task-branch', agentConversationId: convo.id, agentRoundId: 'round-2-inactive', outputImages: ['branch-output'] }),
      task({ id: 'foreign-task', agentConversationId: 'other-conversation', agentRoundId: 'other-round', outputImages: ['foreign-output'] }),
    ]

    expect(collectAgentConversationExportImageIds(convo, tasks)).toEqual(['input-a', 'output-1', 'output-2'])
    expect(collectAgentConversationExportImageIds(convo, tasks, 'all-branches')).toEqual(['input-a', 'output-1', 'output-2', 'branch-output'])
  })

  it('reports export disabled reasons for empty, running, and exporting conversations', () => {
    expect(getAgentConversationExportDisabledReason(null)).toBe('没有可导出的对话')
    expect(getAgentConversationExportDisabledReason(conversation({ rounds: [], messages: [] }))).toBe('当前对话为空')
    expect(getAgentConversationExportDisabledReason(conversation({
      rounds: [
        {
          id: 'running-round',
          index: 1,
          parentRoundId: null,
          userMessageId: 'user',
          prompt: '生成中',
          inputImageIds: [],
          outputTaskIds: [],
          status: 'running',
          error: null,
          createdAt: 1,
          finishedAt: null,
        },
      ],
    }))).toBe('生成中，完成后再导出')
    expect(getAgentConversationExportDisabledReason(conversation(), true)).toBe('正在导出当前对话')
  })

  it('sanitizes archive path segments', () => {
    expect(sanitizeArchiveSegment('  A/B:C* D  ', 'fallback')).toBe('ABC-D')
    expect(sanitizeArchiveSegment('***', 'fallback')).toBe('fallback')
  })
})
