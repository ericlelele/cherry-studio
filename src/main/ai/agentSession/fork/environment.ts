import { stat } from 'node:fs/promises'

import * as z from 'zod'

import { application } from '@application'
import type { CallContext } from '@cherrystudio/plugin-sdk/server'
import { agentWorkspaceProvisionerToken } from '@cherrystudio/plugin-sdk/server/agent'
import type { AgentSessionForkService, ProvisionedForkEnvironment } from '@data/services/AgentSessionForkService'
import {
  agentWorkspaceEnvironmentService,
  normalizeEnvironmentPath
} from '@data/services/AgentWorkspaceEnvironmentService'
import { validateProvisionerInput } from '@main/ai/agents/WorkspaceEnvironmentService'
import { AgentSessionForkError } from '@main/ai/runtime/fork'
import type { AgentSessionForkTargetEnvironment } from '@shared/ipc/schemas/ai'
import { AbsoluteFilePathSchema } from '@shared/types/file'

import { type AgentSessionForkResources, writeForkResources } from './resources'

function getProvider(pluginId: string, provisionerId: string) {
  const provider = application
    .get('PluginRegistryService')
    .getProvider(agentWorkspaceProvisionerToken, provisionerId, pluginId)
  if (!provider) throw new AgentSessionForkError('workspace_changed')
  return provider
}

export async function provisionForkEnvironment(
  source: ReturnType<AgentSessionForkService['read']>,
  target: Extract<AgentSessionForkTargetEnvironment, { kind: 'provision' }>,
  ctx: CallContext,
  resources: AgentSessionForkResources,
  operationId: string,
  reservations: DisposableStack
): Promise<ProvisionedForkEnvironment> {
  const { pluginId, provisionerId } = target
  const provider = getProvider(pluginId, provisionerId)
  const options = await validateProvisionerInput(provider.optionsSchema, target.options)
  if (!options.ok) throw new AgentSessionForkError('operation_failed', options.message)
  const parentPath = source.workspace.path
  if (!(await provider.isApplicable({ parentPath }, ctx))) throw new AgentSessionForkError('workspace_changed')
  const environment = source.environment
  let environmentState: unknown
  if (environment?.pluginId === pluginId && environment.provisionerId === provisionerId) {
    const state = await validateProvisionerInput(
      provider.stateSchema,
      agentWorkspaceEnvironmentService.getProvisionerState(environment.id)
    )
    if (!state.ok) throw new AgentSessionForkError('workspace_changed')
    environmentState = state.value
  }
  ctx.signal.throwIfAborted()
  const result = await provider.provision(
    {
      parentPath,
      options: options.value,
      source: { kind: 'fork', workingDirectory: environment?.path ?? parentPath, environmentState },
      onProgress: (progress) =>
        application.get('IpcApiService').broadcast('agent.workspace.environment.progress', { operationId, progress })
    },
    ctx
  )
  const directory = AbsoluteFilePathSchema.parse(normalizeEnvironmentPath(result.path))
  if (
    agentWorkspaceEnvironmentService.hasTrackedPath(directory) ||
    agentWorkspaceEnvironmentService.isClaimedByWorkspace(directory)
  )
    throw new AgentSessionForkError('workspace_changed')
  reservations.defer(application.get('AgentWorkspaceStorageService').reserveEnvironmentPath(directory))
  try {
    resources.provisionedEnvironment = { pluginId, provisionerId, path: directory, state: z.json().parse(result.state) }
  } catch (error) {
    await provider.rollback({ path: directory, state: result.state }, { ...ctx, signal: new AbortController().signal })
    throw error
  }
  await writeForkResources(resources)
  ctx.signal.throwIfAborted()
  const state = await validateProvisionerInput(provider.stateSchema, result.state)
  if (!state.ok) throw new AgentSessionForkError('operation_failed', state.message)
  if (!(await stat(directory)).isDirectory()) throw new AgentSessionForkError('workspace_changed')
  return {
    pluginId,
    provisionerId,
    path: directory,
    name: result.name,
    provisionerStateJson: JSON.stringify(z.json().parse(state.value)),
    entityWrites: result.entityWrites
  }
}

export async function rollbackForkEnvironment(
  environment: NonNullable<AgentSessionForkResources['provisionedEnvironment']>,
  ctx: CallContext
): Promise<void> {
  const provider = getProvider(environment.pluginId, environment.provisionerId)
  if (
    agentWorkspaceEnvironmentService.hasTrackedPath(environment.path) ||
    agentWorkspaceEnvironmentService.isClaimedByWorkspace(environment.path)
  ) {
    throw new AgentSessionForkError('workspace_changed')
  }
  await provider.rollback(
    { path: environment.path, state: environment.state },
    { ...ctx, signal: new AbortController().signal }
  )
}
