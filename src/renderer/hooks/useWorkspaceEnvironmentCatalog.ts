import { useCallback, useSyncExternalStore } from 'react'

import { workspaceEnvironmentCatalogService as catalog } from '@renderer/services/agents'

export function useWorkspaceEnvironmentCatalog(workspaceId: string | null) {
  const subscribe = useCallback((listener: () => void) => catalog.subscribe(workspaceId, listener), [workspaceId])
  const snapshot = useSyncExternalStore(subscribe, () => catalog.getSnapshot(workspaceId))
  const refresh = useCallback(() => catalog.refresh(workspaceId), [workspaceId])
  return { ...snapshot, refresh }
}
