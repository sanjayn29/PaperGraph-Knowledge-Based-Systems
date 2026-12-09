import { Network, X } from 'lucide-react'
import { lazy, Suspense, useMemo, useState } from 'react'
import { useOutletContext } from 'react-router-dom'
import { Badge, Card, CardBody, CardHeader, EmptyState, ErrorState, Select, Skeleton, StatTile } from '../../components/common'
import { useAnalysisSection } from '../../hooks/useAnalysisSection'
import { useDebounce } from '../../hooks/useDebounce'
import { domainColorVar } from '../../utils/domains'
import { fmt } from '../../utils/format'

const ConceptGraph = lazy(() => import('../../components/graphs/ConceptGraph').then((m) => ({ default: m.ConceptGraph })))

const SIZE_OPTIONS = [40, 60, 100, 200, 400, 1000].map((n) => ({ value: String(n), label: n === 1000 ? 'All nodes' : `Top ${n} by degree` }))

export default function KnowledgeGraph() {
  const { analysisId } = useOutletContext()
  const [maxNodes, setMaxNodes] = useState('60')
  const [minWeight, setMinWeight] = useState(1)
  const [focus, setFocus] = useState(null)
  const weight = useDebounce(minWeight, 300)
  const params = { max_nodes: maxNodes, min_weight: weight, ...(focus ? { focus } : {}) }
  const resource = useAnalysisSection(analysisId, 'graph', params)
  // Keep the previous graph on screen while a new filter loads.
  const [last, setLast] = useState(null)
  if (resource.data && resource.data !== last) setLast(resource.data)
  const data = resource.data || last

  if (resource.error) return <ErrorState error={resource.error} onRetry={resource.reload} />
  if (!data) return <Skeleton className="h-[560px]" />
  if (!data.total_nodes) return <EmptyState icon={Network} title="Graph is empty" description="No concepts to visualize." />

  return (
    <GraphBody
      data={data}
      loading={resource.loading}
      maxNodes={maxNodes}
      setMaxNodes={setMaxNodes}
      minWeight={minWeight}
      setMinWeight={setMinWeight}
      setFocus={setFocus}
    />
  )
}

function GraphBody({ data, loading, maxNodes, setMaxNodes, minWeight, setMinWeight, setFocus }) {
  const [selected, setSelected] = useState(null)
  const [hidden, setHidden] = useState(() => new Set())
  const [search, setSearch] = useState('')
  const [focusRequest, setFocusRequest] = useState(null)
  const gs = data.graph_summary || {}
  const paperById = useMemo(() => Object.fromEntries(data.papers.map((p) => [p.paper_id, p])), [data.papers])

  const { nodes, links } = useMemo(() => {
    const nodes = data.nodes.filter((n) => !hidden.has(n.domain || 'Unknown'))
    const ids = new Set(nodes.map((n) => n.id))
    return { nodes, links: data.links.filter((l) => ids.has(l.source) && ids.has(l.target)) }
  }, [data, hidden])

  const domainsPresent = useMemo(() => {
    const counts = {}
    data.nodes.forEach((n) => (counts[n.domain || 'Unknown'] = (counts[n.domain || 'Unknown'] || 0) + 1))
    return Object.entries(counts).sort((a, b) => b[1] - a[1])
  }, [data.nodes])

  const node = selected ? data.nodes.find((n) => n.id === selected) : null
  const connections = useMemo(() => {
    if (!selected) return []
    return data.links
      .filter((l) => l.source === selected || l.target === selected)
      .map((l) => ({ concept: l.source === selected ? l.target : l.source, weight: l.weight, papers: l.supporting_papers }))
      .sort((a, b) => b.weight - a.weight)
  }, [data.links, selected])

  const goTo = (concept) => {
    if (!concept) return
    if (!data.all_concepts.includes(concept)) return
    if (!data.nodes.some((n) => n.id === concept)) setFocus(concept) // fetch it with its neighbourhood
    setSelected(concept)
    setFocusRequest({ id: concept, t: Date.now() })
  }

  const toggleDomain = (d) =>
    setHidden((h) => {
      const next = new Set(h)
      next.has(d) ? next.delete(d) : next.add(d)
      return next
    })

  return (
    <div className="space-y-4">
      <div className="grid grid-cols-2 gap-3 lg:grid-cols-4">
        <StatTile label="Nodes" value={gs.node_count ?? data.total_nodes} />
        <StatTile label="Edges" value={gs.edge_count ?? data.total_edges} />
        <StatTile label="Density" value={gs.density != null ? Number(gs.density).toFixed(4) : '—'} />
        <StatTile label="Components" value={gs.connected_components ?? '—'} />
      </div>

      <Card>
        <CardBody className="flex flex-wrap items-end gap-3">
          <div className="w-full sm:w-72">
            <label htmlFor="concept-search" className="mb-1 block text-xs font-medium text-gray-600 dark:text-gray-400">
              Find concept
            </label>
            <input
              id="concept-search"
              list="concept-options"
              className="input"
              placeholder="Type a concept and press Enter"
              value={search}
              onChange={(e) => {
                setSearch(e.target.value)
                if (data.all_concepts.includes(e.target.value)) goTo(e.target.value)
              }}
              onKeyDown={(e) => {
                if (e.key !== 'Enter') return
                const q = search.toLowerCase()
                goTo(data.all_concepts.find((c) => c.toLowerCase() === q) || data.all_concepts.find((c) => c.toLowerCase().includes(q)))
              }}
            />
            <datalist id="concept-options">
              {data.all_concepts.slice(0, 1500).map((c) => (
                <option key={c} value={c} />
              ))}
            </datalist>
          </div>
          <Select label="Nodes shown" value={maxNodes} onChange={setMaxNodes} options={SIZE_OPTIONS} className="w-48" />
          <div className="w-48">
            <label htmlFor="min-weight" className="mb-1 block text-xs font-medium text-gray-600 dark:text-gray-400">
              Min. edge weight: <span className="tabular-nums">{minWeight}</span>
            </label>
            <input
              id="min-weight"
              type="range"
              min={1}
              max={Math.max(1, data.max_weight)}
              value={minWeight}
              onChange={(e) => setMinWeight(Number(e.target.value))}
              className="w-full accent-brand-600"
            />
          </div>
          <span className="ml-auto text-xs text-gray-500 dark:text-gray-400" aria-live="polite">
            {loading ? 'Updating…' : `Showing ${nodes.length} of ${data.total_nodes} concepts · ${links.length} edges`}
          </span>
        </CardBody>
      </Card>

      <div className="grid gap-4 xl:grid-cols-[1fr_20rem]">
        <Card className="p-2">
          <Suspense fallback={<Skeleton className="h-[560px]" />}>
            <ConceptGraph
              nodes={nodes}
              links={links}
              domains={data.domains}
              maxWeight={data.max_weight}
              selected={selected}
              onSelect={setSelected}
              focusRequest={focusRequest}
            />
          </Suspense>
          <p className="px-2 pt-2 pb-1 text-[11px] text-gray-500 dark:text-gray-400">
            Scroll to zoom · drag background to pan · drag nodes to reposition · click a node for details. Ringed nodes are the top candidate’s concepts;
            edge width is co-occurrence weight (number of shared papers).
          </p>
        </Card>

        <div className="space-y-4">
          <Card>
            <CardHeader title={node ? node.id : 'Concept details'} actions={node && (
              <button onClick={() => setSelected(null)} className="rounded p-1 text-gray-400 hover:text-gray-700" aria-label="Clear selection">
                <X className="h-4 w-4" />
              </button>
            )} />
            <CardBody className="space-y-3 text-sm">
              {!node ? (
                <p className="text-gray-500 dark:text-gray-400">Select a node to see its domain, supporting papers and connected concepts.</p>
              ) : (
                <>
                  <div className="flex flex-wrap gap-1.5">
                    <Badge>
                      <span className="h-2 w-2 rounded-full" style={{ background: domainColorVar(node.domain, data.domains) }} aria-hidden />
                      {node.domain || 'Unknown'}
                      {node.domain_confidence != null && ` · ${fmt(node.domain_confidence, 2)}`}
                    </Badge>
                    {node.highlight && <Badge tone="brand">Top candidate concept</Badge>}
                  </div>
                  <dl className="grid grid-cols-3 gap-2 text-center text-xs">
                    <Stat k="Degree" v={node.degree} />
                    <Stat k="Papers" v={node.paper_count} />
                    <Stat k="Frequency" v={node.frequency} />
                  </dl>
                  <div>
                    <div className="label mb-1">Supporting papers</div>
                    <ul className="space-y-1 text-xs">
                      {node.papers.map((pid) => (
                        <li key={pid} className="text-gray-700 dark:text-gray-300">
                          {paperById[pid]?.title || pid} <span className="text-gray-400">({paperById[pid]?.year ?? 'N/A'})</span>
                        </li>
                      ))}
                    </ul>
                  </div>
                  <div>
                    <div className="label mb-1">Connected concepts ({connections.length})</div>
                    <ul className="max-h-60 space-y-0.5 overflow-y-auto text-xs">
                      {connections.map((c) => (
                        <li key={c.concept}>
                          <button
                            onClick={() => goTo(c.concept)}
                            className="flex w-full justify-between gap-2 rounded px-1.5 py-1 text-left hover:bg-gray-100 dark:hover:bg-gray-800"
                          >
                            <span className="truncate text-gray-700 dark:text-gray-300">{c.concept}</span>
                            <span className="shrink-0 tabular-nums text-gray-500">w={c.weight}</span>
                          </button>
                        </li>
                      ))}
                    </ul>
                  </div>
                </>
              )}
            </CardBody>
          </Card>

          <Card>
            <CardHeader title="Domains" description="Click to show or hide" />
            <CardBody>
              <ul className="space-y-1">
                {domainsPresent.map(([d, count]) => (
                  <li key={d}>
                    <button
                      onClick={() => toggleDomain(d)}
                      aria-pressed={!hidden.has(d)}
                      className={`flex w-full items-center gap-2 rounded px-1.5 py-1 text-left text-xs hover:bg-gray-100 dark:hover:bg-gray-800 ${hidden.has(d) ? 'opacity-40' : ''}`}
                    >
                      <span className="h-2.5 w-2.5 shrink-0 rounded-full" style={{ background: domainColorVar(d, data.domains) }} aria-hidden />
                      <span className="flex-1 truncate text-gray-700 dark:text-gray-300">{d}</span>
                      <span className="tabular-nums text-gray-500">{count}</span>
                    </button>
                  </li>
                ))}
              </ul>
            </CardBody>
          </Card>
        </div>
      </div>
    </div>
  )
}

const Stat = ({ k, v }) => (
  <div className="rounded-lg bg-gray-50 py-2 dark:bg-gray-800/60">
    <dt className="text-gray-500 dark:text-gray-400">{k}</dt>
    <dd className="text-base font-semibold tabular-nums text-gray-900 dark:text-gray-100">{v}</dd>
  </div>
)
