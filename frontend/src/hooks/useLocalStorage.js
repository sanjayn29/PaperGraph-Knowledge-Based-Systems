import { useCallback, useState } from 'react'
import { storage } from '../utils/storage'

export function useLocalStorage(key, initial) {
  const [value, setValue] = useState(() => storage.get(key, initial))
  const update = useCallback(
    (next) => {
      setValue((prev) => {
        const resolved = typeof next === 'function' ? next(prev) : next
        storage.set(key, resolved)
        return resolved
      })
    },
    [key],
  )
  return [value, update]
}
