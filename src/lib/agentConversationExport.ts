import { strToU8 } from 'fflate'
import type { AgentConversation, AgentMessage, AgentRound, StoredImage, TaskParams, TaskRecord } from '../types'

export type AgentConversationExportImageRole = 'input' | 'mask-target' | 'mask' | 'output' | 'partial'
export type AgentConversationExportScope = 'active-path' | 'all-branches'

export interface AgentConversationExportImageFile {
  imageId: string
  path: string
  role: AgentConversationExportImageRole
  roundId?: string
  taskId?: string
  source?: StoredImage['source']
  createdAt?: number
  width?: number
  height?: number
}

export interface AgentConversationExportManifest {
  version: number
  type: 'agent-conversation'
  exportedAt: string
  scope: AgentConversationExportScope
  conversation: Pick<AgentConversation, 'id' | 'title' | 'activeRoundId' | 'createdAt' | 'updatedAt'>
  activePathRoundIds: string[]
  roundCount: number
  taskCount: number
  imageCount: number
  missingImageIds: string[]
  imageFiles: AgentConversationExportImageFile[]
  rounds: Array<{
    id: string
    index: number
    parentRoundId?: string | null
    status: AgentRound['status']
    error: string | null
    prompt: string
    createdAt: number
    finishedAt: number | null
    messages: Array<Pick<AgentMessage, 'id' | 'role' | 'content' | 'createdAt'>>
    tasks: Array<{
      id: string
      status: TaskRecord['status']
      error: string | null
      prompt: string
      apiProvider?: TaskRecord['apiProvider']
      apiProfileName?: string
      apiModel?: string
      params: TaskParams
      actualParams?: Partial<TaskParams>
      outputImages: AgentConversationExportImageFile[]
      partialImages: AgentConversationExportImageFile[]
    }>
  }>
}

export type AgentConversationArchiveFiles = Record<string, Uint8Array | [Uint8Array, { mtime: Date }]>

export interface AgentConversationArchiveBundle {
  fileNameBase: string
  files: AgentConversationArchiveFiles
  manifest: AgentConversationExportManifest
  markdown: string
  imageCount: number
  missingImageIds: string[]
}

interface BuildAgentConversationArchiveInput {
  conversation: AgentConversation
  tasks: TaskRecord[]
  images: StoredImage[]
  scope?: AgentConversationExportScope
  exportedAt?: number
}

const IMAGE_EXTENSION_BY_MIME: Record<string, string> = {
  'image/png': 'png',
  'image/jpeg': 'jpg',
  'image/jpg': 'jpg',
  'image/webp': 'webp',
  'image/gif': 'gif',
}

const ARCHIVE_PATH_RESERVED_CHARS = /[<>:"/\\|?*\x00-\x1f]/g

/** 判断当前 Agent 对话是否适合导出，供 Header 与移动顶栏共用禁用原因。 */
export function getAgentConversationExportDisabledReason(conversation: AgentConversation | null | undefined, exporting = false): string | null {
  if (exporting) return '正在导出当前对话'
  if (!conversation) return '没有可导出的对话'
  if (conversation.rounds.length === 0 && conversation.messages.length === 0) return '当前对话为空'
  if (conversation.rounds.some((round) => round.status === 'running')) return '生成中，完成后再导出'
  return null
}

/** 收集单个对话导出需要读取的图片 id，避免导出前加载整个 IndexedDB 图片库。 */
export function collectAgentConversationExportImageIds(conversation: AgentConversation, tasks: TaskRecord[], scope: AgentConversationExportScope = 'active-path') {
  const ids: string[] = []
  const add = (id?: string | null) => {
    if (id) ids.push(id)
  }
  const selectedRounds = getSelectedConversationRounds(conversation, scope)
  const selectedRoundIds = new Set(selectedRounds.map((round) => round.id))
  const roundsById = new Map(selectedRounds.map((round) => [round.id, round]))
  const conversationTaskIds = new Set<string>()

  for (const round of selectedRounds) {
    for (const id of round.inputImageIds) add(id)
    add(round.maskTargetImageId)
    add(round.maskImageId)
    for (const taskId of round.outputTaskIds) conversationTaskIds.add(taskId)
  }

  for (const message of conversation.messages) {
    if (!selectedRoundIds.has(message.roundId)) continue
    for (const id of message.inputImageIds ?? []) add(id)
    add(message.maskTargetImageId)
    add(message.maskImageId)
  }

  for (const task of tasks) {
    if (
      (task.agentRoundId && roundsById.has(task.agentRoundId)) ||
      (!task.agentRoundId && scope === 'all-branches' && task.agentConversationId === conversation.id) ||
      conversationTaskIds.has(task.id)
    ) {
      for (const id of task.inputImageIds ?? []) add(id)
      add(task.maskTargetImageId)
      add(task.maskImageId)
      for (const id of task.outputImages ?? []) add(id)
      for (const id of task.streamPartialImageIds ?? []) add(id)
    }
  }

  return Array.from(new Set(ids))
}

/** 构建单个 Agent 对话归档包的文件清单；调用方负责 zip 与浏览器下载。 */
export function buildAgentConversationArchive({
  conversation,
  tasks,
  images,
  scope = 'active-path',
  exportedAt = Date.now(),
}: BuildAgentConversationArchiveInput): AgentConversationArchiveBundle {
  const activePathRoundIds = getActivePathRoundIds(conversation)
  const orderedRounds = getSelectedConversationRounds(conversation, scope)
  const imageById = new Map(images.map((image) => [image.id, image]))
  const taskById = new Map(tasks.map((task) => [task.id, task]))
  const files: AgentConversationArchiveFiles = {}
  const usedPaths = new Set<string>()
  const imagePathById = new Map<string, AgentConversationExportImageFile>()
  const imageFiles: AgentConversationExportImageFile[] = []
  const missingImageIds = new Set<string>()
  const exportedDate = new Date(exportedAt)
  const fileNameBase = sanitizeArchiveSegment(conversation.title || 'agent-conversation', 'agent-conversation', 64)

  const reserveImage = (
    imageId: string,
    pathFactory: (ext: string) => string,
    meta: Omit<AgentConversationExportImageFile, 'imageId' | 'path' | 'source' | 'createdAt' | 'width' | 'height'>,
  ): AgentConversationExportImageFile | null => {
    const existing = imagePathById.get(imageId)
    if (existing) return existing

    const image = imageById.get(imageId)
    if (!image) {
      missingImageIds.add(imageId)
      return null
    }

    const { ext, bytes } = imageDataUrlToBytes(image.dataUrl)
    const path = uniqueArchivePath(pathFactory(ext), usedPaths)
    files[path] = [bytes, { mtime: getZipMtime(image.createdAt, exportedAt) }]
    const file: AgentConversationExportImageFile = {
      imageId,
      path,
      ...meta,
      source: image.source,
      createdAt: image.createdAt,
      width: image.width,
      height: image.height,
    }
    imagePathById.set(imageId, file)
    imageFiles.push(file)
    return file
  }

  const manifestRounds: AgentConversationExportManifest['rounds'] = []

  for (const round of orderedRounds) {
    const roundLabel = getRoundFolderName(round)
    const roundTasks = getTasksForRound(conversation, round, tasks, taskById)
    const roundMessages = conversation.messages
      .filter((message) => message.roundId === round.id)
      .sort((a, b) => a.createdAt - b.createdAt)
      .map((message) => ({
        id: message.id,
        role: message.role,
        content: message.content,
        createdAt: message.createdAt,
      }))

    round.inputImageIds.forEach((imageId, index) => {
      reserveImage(imageId, (ext) => `references/${roundLabel}/input-${pad2(index + 1)}.${ext}`, {
        role: 'input',
        roundId: round.id,
      })
    })
    if (round.maskTargetImageId) {
      reserveImage(round.maskTargetImageId, (ext) => `references/${roundLabel}/mask-target.${ext}`, {
        role: 'mask-target',
        roundId: round.id,
      })
    }
    if (round.maskImageId) {
      reserveImage(round.maskImageId, (ext) => `references/${roundLabel}/mask.${ext}`, {
        role: 'mask',
        roundId: round.id,
      })
    }

    const taskSummaries: AgentConversationExportManifest['rounds'][number]['tasks'] = []
    roundTasks.forEach((task, taskIndex) => {
      const taskLabel = `task-${pad2(taskIndex + 1)}-${sanitizeArchiveSegment(task.prompt, 'image', 28)}`
      const outputImages = (task.outputImages ?? [])
        .map((imageId, imageIndex) => reserveImage(imageId, (ext) => `images/${roundLabel}/${taskLabel}-${pad2(imageIndex + 1)}.${ext}`, {
          role: 'output',
          roundId: round.id,
          taskId: task.id,
        }))
        .filter((file): file is AgentConversationExportImageFile => file != null)
      const partialImages = (task.streamPartialImageIds ?? [])
        .map((imageId, imageIndex) => reserveImage(imageId, (ext) => `partials/${roundLabel}/${taskLabel}-partial-${pad2(imageIndex + 1)}.${ext}`, {
          role: 'partial',
          roundId: round.id,
          taskId: task.id,
        }))
        .filter((file): file is AgentConversationExportImageFile => file != null)

      taskSummaries.push({
        id: task.id,
        status: task.status,
        error: task.error,
        prompt: task.prompt,
        apiProvider: task.apiProvider,
        apiProfileName: task.apiProfileName,
        apiModel: task.apiModel,
        params: task.params,
        actualParams: task.actualParams,
        outputImages,
        partialImages,
      })
    })

    manifestRounds.push({
      id: round.id,
      index: round.index,
      parentRoundId: round.parentRoundId ?? null,
      status: round.status,
      error: round.error,
      prompt: round.prompt,
      createdAt: round.createdAt,
      finishedAt: round.finishedAt,
      messages: roundMessages,
      tasks: taskSummaries,
    })
  }

  const manifest: AgentConversationExportManifest = {
    version: 1,
    type: 'agent-conversation',
    exportedAt: exportedDate.toISOString(),
    scope,
    conversation: {
      id: conversation.id,
      title: conversation.title,
      activeRoundId: conversation.activeRoundId ?? null,
      createdAt: conversation.createdAt,
      updatedAt: conversation.updatedAt,
    },
    activePathRoundIds,
    roundCount: manifestRounds.length,
    taskCount: manifestRounds.reduce((count, round) => count + round.tasks.length, 0),
    imageCount: imageFiles.length,
    missingImageIds: Array.from(missingImageIds),
    imageFiles,
    rounds: manifestRounds,
  }
  const markdown = buildConversationMarkdown(manifest)

  files['manifest.json'] = [strToU8(JSON.stringify(manifest, null, 2)), { mtime: exportedDate }]
  files['conversation.md'] = [strToU8(markdown), { mtime: exportedDate }]

  return {
    fileNameBase,
    files,
    manifest,
    markdown,
    imageCount: imageFiles.length,
    missingImageIds: Array.from(missingImageIds),
  }
}

function buildConversationMarkdown(manifest: AgentConversationExportManifest) {
  const lines: string[] = [
    `# ${manifest.conversation.title || 'Agent 对话'}`,
    '',
    '## 核心概览',
    '',
    `本归档导出自 GPT Image Playground 的单个 Agent 对话，共 ${manifest.roundCount} 轮、${manifest.taskCount} 个图像任务、${manifest.imageCount} 张图片。归档包含可读对话记录、机器可解析的 manifest.json，以及按轮次组织的图片文件。`,
    '',
    '## 基本信息',
    '',
    `- 导出时间：${manifest.exportedAt}`,
    `- 对话 ID：${manifest.conversation.id}`,
    `- 活跃轮次 ID：${manifest.conversation.activeRoundId ?? '无'}`,
    `- 缺失图片：${manifest.missingImageIds.length > 0 ? manifest.missingImageIds.join(', ') : '无'}`,
    '',
    '## 对话过程',
    '',
  ]

  for (const round of manifest.rounds) {
    lines.push(`### 第 ${round.index} 轮`)
    lines.push('')
    lines.push(`- 状态：${round.status}${round.error ? `（${round.error}）` : ''}`)
    lines.push(`- 轮次 ID：${round.id}`)
    if (round.parentRoundId) lines.push(`- 父轮次 ID：${round.parentRoundId}`)
    lines.push('')

    for (const message of round.messages) {
      lines.push(`#### ${message.role === 'user' ? '用户' : 'Agent'}`)
      lines.push('')
      lines.push(message.content.trim() || '（空）')
      lines.push('')
    }

    const outputImages = round.tasks.flatMap((task) => task.outputImages)
    const partialImages = round.tasks.flatMap((task) => task.partialImages)
    if (outputImages.length > 0) {
      lines.push('#### 生成图片')
      lines.push('')
      outputImages.forEach((image, index) => {
        lines.push(`![第${round.index}轮输出${index + 1}](${image.path})`)
        lines.push('')
      })
    }
    if (partialImages.length > 0) {
      lines.push('#### 中间步骤图片')
      lines.push('')
      partialImages.forEach((image, index) => {
        lines.push(`- [第${round.index}轮中间图${index + 1}](${image.path})`)
      })
      lines.push('')
    }

    if (round.tasks.length > 0) {
      lines.push('#### 图像任务')
      lines.push('')
      round.tasks.forEach((task, index) => {
        const size = task.actualParams?.size ?? task.params.size
        lines.push(`${index + 1}. ${task.status}${task.error ? `：${task.error}` : ''}`)
        lines.push(`   - 模型：${task.apiModel ?? '未记录'}`)
        lines.push(`   - Provider：${task.apiProvider ?? '未记录'}${task.apiProfileName ? ` / ${task.apiProfileName}` : ''}`)
        lines.push(`   - 尺寸：${size ?? '未记录'}`)
        lines.push(`   - Prompt：${task.prompt || '未记录'}`)
      })
      lines.push('')
    }
  }

  return `${lines.join('\n').trimEnd()}\n`
}

function getTasksForRound(
  conversation: AgentConversation,
  round: AgentRound,
  tasks: TaskRecord[],
  taskById: Map<string, TaskRecord>,
) {
  const ordered: TaskRecord[] = []
  const seen = new Set<string>()
  const add = (task: TaskRecord | undefined) => {
    if (!task || seen.has(task.id)) return
    seen.add(task.id)
    ordered.push(task)
  }

  round.outputTaskIds.forEach((taskId) => add(taskById.get(taskId)))
  tasks
    .filter((task) => task.agentConversationId === conversation.id && task.agentRoundId === round.id)
    .sort((a, b) => a.createdAt - b.createdAt)
    .forEach(add)
  return ordered
}

function getSelectedConversationRounds(conversation: AgentConversation, scope: AgentConversationExportScope) {
  return scope === 'all-branches' ? getOrderedConversationRounds(conversation) : getActivePathRounds(conversation)
}

function getActivePathRoundIds(conversation: AgentConversation) {
  return getActivePathRounds(conversation).map((round) => round.id)
}

function getActivePathRounds(conversation: AgentConversation) {
  const activeRoundId = conversation.activeRoundId && conversation.rounds.some((round) => round.id === conversation.activeRoundId)
    ? conversation.activeRoundId
    : getLatestConversationLeafId(conversation)
  if (!activeRoundId) return []

  const byId = new Map(conversation.rounds.map((round) => [round.id, round]))
  const path: AgentRound[] = []
  const seen = new Set<string>()
  let current = byId.get(activeRoundId) ?? null
  while (current && !seen.has(current.id)) {
    seen.add(current.id)
    path.unshift(current)
    current = current.parentRoundId ? byId.get(current.parentRoundId) ?? null : null
  }
  return path
}

function getLatestConversationLeafId(conversation: AgentConversation) {
  const roots = getConversationRoundChildren(conversation, null)
  let currentId = roots[roots.length - 1]?.id ?? null
  while (currentId) {
    const children = getConversationRoundChildren(conversation, currentId)
    const nextId = children[children.length - 1]?.id ?? null
    if (!nextId) return currentId
    currentId = nextId
  }
  return null
}

function getConversationRoundChildren(conversation: AgentConversation, parentRoundId: string | null) {
  return conversation.rounds
    .filter((round) => (round.parentRoundId ?? null) === parentRoundId)
    .sort(compareRounds)
}

function getOrderedConversationRounds(conversation: AgentConversation) {
  const byParent = new Map<string, AgentRound[]>()
  for (const round of conversation.rounds) {
    const key = round.parentRoundId ?? ''
    byParent.set(key, [...(byParent.get(key) ?? []), round])
  }
  for (const rounds of byParent.values()) {
    rounds.sort(compareRounds)
  }

  const ordered: AgentRound[] = []
  const seen = new Set<string>()
  const visit = (parentRoundId: string | null) => {
    for (const round of byParent.get(parentRoundId ?? '') ?? []) {
      if (seen.has(round.id)) continue
      seen.add(round.id)
      ordered.push(round)
      visit(round.id)
    }
  }

  visit(null)
  conversation.rounds
    .filter((round) => !seen.has(round.id))
    .sort(compareRounds)
    .forEach((round) => {
      seen.add(round.id)
      ordered.push(round)
    })
  return ordered
}

function compareRounds(a: AgentRound, b: AgentRound) {
  return a.index - b.index || a.createdAt - b.createdAt || a.id.localeCompare(b.id)
}

function getRoundFolderName(round: AgentRound) {
  return `round-${pad2(round.index)}-${sanitizeArchiveSegment(round.prompt, 'agent', 24)}`
}

export function sanitizeArchiveSegment(value: string, fallback = 'item', maxLength = 48) {
  const cleaned = value
    .replace(ARCHIVE_PATH_RESERVED_CHARS, '')
    .trim()
    .replace(/\s+/g, '-')
    .replace(/^-+|-+$/g, '')
    .replace(/^\.+|\.+$/g, '')
    .slice(0, maxLength)
    .trim()
  return cleaned || fallback
}

function getZipMtime(value: number | undefined, fallback: number) {
  const time = typeof value === 'number' && Number.isFinite(value) ? value : fallback
  const minZipTime = Date.UTC(1980, 0, 1)
  return new Date(Math.max(time, minZipTime))
}

function uniqueArchivePath(path: string, usedPaths: Set<string>) {
  if (!usedPaths.has(path)) {
    usedPaths.add(path)
    return path
  }
  const dot = path.lastIndexOf('.')
  const base = dot >= 0 ? path.slice(0, dot) : path
  const ext = dot >= 0 ? path.slice(dot) : ''
  let index = 2
  let candidate = `${base}-${index}${ext}`
  while (usedPaths.has(candidate)) {
    index++
    candidate = `${base}-${index}${ext}`
  }
  usedPaths.add(candidate)
  return candidate
}

function imageDataUrlToBytes(dataUrl: string): { ext: string; bytes: Uint8Array } {
  const match = dataUrl.match(/^data:([^;,]+);base64,(.*)$/)
  if (!match) throw new Error('无法解析图片 data URL')
  const mime = match[1].toLowerCase()
  const ext = IMAGE_EXTENSION_BY_MIME[mime] ?? mime.split('/')[1] ?? 'png'
  const binary = atob(match[2])
  const bytes = new Uint8Array(binary.length)
  for (let i = 0; i < binary.length; i++) bytes[i] = binary.charCodeAt(i)
  return { ext, bytes }
}

function pad2(value: number) {
  return String(value).padStart(2, '0')
}
