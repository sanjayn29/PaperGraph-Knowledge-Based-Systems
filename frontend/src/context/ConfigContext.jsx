import { createContext, useContext } from 'react'
import { api } from '../services/api'
import { useResource } from '../hooks/useResource'

const ConfigContext = createContext(null)

/** Backend configuration + component status (SE-TGN, GCN, embeddings, LLM). */
export function ConfigProvider({ children }) {
  const value = useResource('config', api.config)
  return <ConfigContext.Provider value={value}>{children}</ConfigContext.Provider>
}

export const useConfig = () => useContext(ConfigContext)
