import { useEffect, useMemo, useRef, useState } from 'react'
import ForceGraph2D from 'react-force-graph-2d'
import { useTheme } from '../../context/ThemeContext'
import { domainColorVar, resolveCssColor } from '../../utils/domains'

/**
 * Force-directed rendering of the concept co-occurrence graph.
 * Zoom/pan (wheel/drag on background) and node dragging come from force-graph;
 * the selected node and its neighbours are highlighted, edge width encodes
 * co-occurrence weight, node colour encodes scientific domain.
 */
export function ConceptGraph({ nodes, links, domains, maxWeight, selected, onSelect, focusRequest }) {
  const fgRef = useRef(null)
  const wrapRef = useRef(null)
  const [size, setSize] = useState({ width: 800, height: 560 })
  const { theme } = useTheme()

  // force-graph mutates node/link objects, so give it its own copies.
  const graphData = useMemo(
    () => ({ nodes: nodes.map((n) => ({ ...n })), links: links.map((l) => ({ ...l })) }),
    [nodes, links],
  )

  // Node radius relative to the best-connected node shown (3–9 graph units).
  const maxDegree = useMemo(() => Math.max(1, ...nodes.map((n) => n.degree || 0)), [nodes])
  const radius = (n) => 3 + 6 * Math.sqrt((n.degree || 0) / maxDegree)

  const neighbours = useMemo(() => {
    const map = new Map()
    links.forEach((l) => {
      if (!map.has(l.source)) map.set(l.source, new Set())
      if (!map.has(l.target)) map.set(l.target, new Set())
      map.get(l.source).add(l.target)
      map.get(l.target).add(l.source)
    })
    return map
  }, [links])

  const colors = useMemo(() => {
    const byDomain = {}
    domains.forEach((d) => (byDomain[d] = resolveCssColor(domainColorVar(d, domains))))
    return {
      byDomain,
      other: resolveCssColor('var(--series-other)'),
      text: theme === 'dark' ? '#d1d5db' : '#374151',
      link: theme === 'dark' ? 'rgba(156,163,175,0.18)' : 'rgba(107,114,128,0.18)',
      linkHi: theme === 'dark' ? 'rgba(51,140,237,0.85)' : 'rgba(35,112,205,0.8)',
      ring: theme === 'dark' ? '#f9fafb' : '#111827',
      dim: theme === 'dark' ? 'rgba(75,85,99,0.35)' : 'rgba(209,213,219,0.6)',
    }
    // theme is a dependency so CSS variables are re-read after a theme switch
  }, [domains, theme])

  useEffect(() => {
    const el = wrapRef.current
    if (!el) return
    const ro = new ResizeObserver(([entry]) => {
      const w = Math.floor(entry.contentRect.width)
      setSize({ width: w, height: Math.max(420, Math.min(680, Math.round(w * 0.62))) })
    })
    ro.observe(el)
    return () => ro.disconnect()
  }, [])

  // Centre on a node when the search asks for it.
  useEffect(() => {
    if (!focusRequest || !fgRef.current) return
    const node = graphData.nodes.find((n) => n.id === focusRequest.id)
    if (node && Number.isFinite(node.x)) {
      fgRef.current.centerAt(node.x, node.y, 600)
      fgRef.current.zoom(2.5, 600)
    }
  }, [focusRequest, graphData])

  // Spread dense co-occurrence graphs out, then fit them to the viewport once settled.
  const fitted = useRef(false)
  useEffect(() => {
    fitted.current = false
    const fg = fgRef.current
    if (!fg) return
    fg.d3Force('charge')?.strength(-180).distanceMax(400)
    fg.d3Force('link')?.distance(70).strength(0.02)
    fg.d3ReheatSimulation()
  }, [graphData])

  const hiSet = selected ? new Set([selected, ...(neighbours.get(selected) || [])]) : null
  const idOf = (end) => (typeof end === 'object' ? end.id : end)

  return (
    <div ref={wrapRef} className="w-full overflow-hidden rounded-lg bg-white dark:bg-gray-950" style={{ height: size.height }}>
      <ForceGraph2D
        ref={fgRef}
        graphData={graphData}
        width={size.width}
        height={size.height}
        backgroundColor="rgba(0,0,0,0)"
        cooldownTicks={150}
        onEngineStop={() => {
          if (!fitted.current) {
            fitted.current = true
            fgRef.current?.zoomToFit(400, 40)
          }
        }}
        nodeId="id"
        nodeLabel={(n) => `${n.id} — ${n.domain || 'Unknown domain'} · ${n.degree} connections · ${n.paper_count} paper(s)`}
        nodeRelSize={4}
        linkWidth={(l) => {
          const base = 0.4 + 2.6 * ((l.weight || 1) / (maxWeight || 1))
          return hiSet && hiSet.has(idOf(l.source)) && hiSet.has(idOf(l.target)) && (idOf(l.source) === selected || idOf(l.target) === selected)
            ? base + 1
            : base
        }}
        linkColor={(l) =>
          selected && (idOf(l.source) === selected || idOf(l.target) === selected) ? colors.linkHi : selected ? colors.dim : colors.link
        }
        onNodeClick={(n) => onSelect(n.id === selected ? null : n.id)}
        onBackgroundClick={() => onSelect(null)}
        nodeCanvasObject={(node, ctx, scale) => {
          const r = radius(node)
          const dimmed = hiSet && !hiSet.has(node.id)
          ctx.beginPath()
          ctx.arc(node.x, node.y, r, 0, 2 * Math.PI)
          ctx.fillStyle = dimmed ? colors.dim : colors.byDomain[node.domain] || colors.other
          ctx.fill()
          // Top-candidate concepts and the selected node get a ring (identity not by colour alone).
          if (node.highlight || node.id === selected) {
            ctx.lineWidth = (node.id === selected ? 2.5 : 1.5) / scale
            ctx.strokeStyle = colors.ring
            ctx.stroke()
          }
          const showLabel = scale > 2.2 || node.highlight || node.id === selected || (hiSet && hiSet.size <= 25 && hiSet.has(node.id))
          if (showLabel && !dimmed) {
            const label = node.id.length > 26 ? `${node.id.slice(0, 24)}…` : node.id
            ctx.font = `${Math.max(2.5, 11 / scale)}px Inter, system-ui, sans-serif`
            ctx.textAlign = 'center'
            ctx.textBaseline = 'top'
            ctx.fillStyle = colors.text
            ctx.fillText(label, node.x, node.y + r + 2 / scale)
          }
        }}
        nodePointerAreaPaint={(node, color, ctx) => {
          const r = radius(node) + 3
          ctx.fillStyle = color
          ctx.beginPath()
          ctx.arc(node.x, node.y, r, 0, 2 * Math.PI)
          ctx.fill()
        }}
      />
    </div>
  )
}
