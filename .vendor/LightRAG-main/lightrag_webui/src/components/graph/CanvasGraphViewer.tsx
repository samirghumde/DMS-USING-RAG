import React, { useEffect, useRef, useState, useCallback, useMemo } from 'react'
import { useGraphStore } from '@/stores/graph'
import { useSettingsStore } from '@/stores/settings'
import useIsDarkMode from '@/hooks/useIsDarkMode'
import useLightragGraph from '@/hooks/useLightragGraph'
import PropertiesView from '@/components/graph/PropertiesView'
import GraphLabels from '@/components/graph/GraphLabels'
import { ZoomIn, ZoomOut, RotateCcw, AlertTriangle, Sparkles } from 'lucide-react'
import Button from '@/components/ui/Button'

interface CanvasGraphViewerProps {
  onRetryWebGL?: () => void
  webglErrorMessage?: string | null
}

export const CanvasGraphViewer: React.FC<CanvasGraphViewerProps> = ({
  onRetryWebGL,
  webglErrorMessage
}) => {
  // Ensure graph data is fetched
  useLightragGraph()

  const canvasRef = useRef<HTMLCanvasElement | null>(null)
  const containerRef = useRef<HTMLDivElement | null>(null)

  const sigmaGraph = useGraphStore.use.sigmaGraph()
  const rawGraph = useGraphStore.use.rawGraph()
  const selectedNode = useGraphStore.use.selectedNode()
  const setSelectedNode = useGraphStore((s) => s.setSelectedNode)
  const isFetching = useGraphStore.use.isFetching()
  const isLayoutComputing = useGraphStore.use.isLayoutComputing()

  const showPropertyPanel = useSettingsStore.use.showPropertyPanel()
  const showNodeLabel = useSettingsStore.use.showNodeLabel()
  const isDarkMode = useIsDarkMode()

  // Camera state: pan offset and zoom
  const [camera, setCamera] = useState({ x: 0, y: 0, zoom: 1 })
  const [hoveredNode, setHoveredNode] = useState<string | null>(null)

  // Interaction tracking
  const isDraggingRef = useRef(false)
  const dragStartRef = useRef({ x: 0, y: 0 })
  const cameraStartRef = useRef({ x: 0, y: 0 })
  const hasMovedRef = useRef(false)

  // Extract nodes and edges for 2D rendering
  const graphData = useMemo(() => {
    if (sigmaGraph && sigmaGraph.order > 0) {
      const nodes: Array<{
        id: string
        label: string
        x: number
        y: number
        size: number
        color: string
      }> = []

      // Bounding box for auto-centering
      let minX = Infinity,
        maxX = -Infinity,
        minY = Infinity,
        maxY = -Infinity

      sigmaGraph.forEachNode((node, attrs: any) => {
        const x = typeof attrs.x === 'number' && !isNaN(attrs.x) ? attrs.x : 0
        const y = typeof attrs.y === 'number' && !isNaN(attrs.y) ? attrs.y : 0
        minX = Math.min(minX, x)
        maxX = Math.max(maxX, x)
        minY = Math.min(minY, y)
        maxY = Math.max(maxY, y)

        nodes.push({
          id: node,
          label: attrs.label || node,
          x,
          y,
          size: Math.max(attrs.size || 8, 6),
          color: attrs.color || '#3b82f6'
        })
      })

      const edges: Array<{
        source: string
        target: string
        color: string
        size: number
      }> = []

      sigmaGraph.forEachEdge((edge, attrs: any, source, target) => {
        edges.push({
          source,
          target,
          color: attrs.color || (isDarkMode ? '#475569' : '#cbd5e1'),
          size: Math.max(attrs.size || 1, 1)
        })
      })

      return { nodes, edges, bounds: { minX, maxX, minY, maxY } }
    }

    // Fallback to rawGraph if sigmaGraph isn't built yet
    if (rawGraph && rawGraph.nodes.length > 0) {
      let minX = Infinity,
        maxX = -Infinity,
        minY = Infinity,
        maxY = -Infinity

      const nodes = rawGraph.nodes.map((n, i) => {
        // Simple circular placement if positions are missing
        const angle = (i / rawGraph.nodes.length) * 2 * Math.PI
        const radius = Math.min(rawGraph.nodes.length * 15, 400)
        const x = typeof n.x === 'number' && !isNaN(n.x) ? n.x : Math.cos(angle) * radius
        const y = typeof n.y === 'number' && !isNaN(n.y) ? n.y : Math.sin(angle) * radius

        minX = Math.min(minX, x)
        maxX = Math.max(maxX, x)
        minY = Math.min(minY, y)
        maxY = Math.max(maxY, y)

        return {
          id: n.id,
          label: n.id,
          x,
          y,
          size: Math.max(n.size || 8, 6),
          color: n.color || '#3b82f6'
        }
      })

      const edges = rawGraph.edges.map((e) => ({
        source: e.source,
        target: e.target,
        color: isDarkMode ? '#475569' : '#cbd5e1',
        size: 1
      }))

      return { nodes, edges, bounds: { minX, maxX, minY, maxY } }
    }

    return { nodes: [], edges: [], bounds: { minX: 0, maxX: 0, minY: 0, maxY: 0 } }
  }, [sigmaGraph, rawGraph, isDarkMode])

  // Center the view on graph data load
  const resetView = useCallback(() => {
    if (!containerRef.current || graphData.nodes.length === 0) {
      setCamera({ x: 0, y: 0, zoom: 1 })
      return
    }

    const { minX, maxX, minY, maxY } = graphData.bounds
    const width = containerRef.current.clientWidth || 800
    const height = containerRef.current.clientHeight || 600

    const graphWidth = Math.max(maxX - minX, 100)
    const graphHeight = Math.max(maxY - minY, 100)

    const scaleX = (width * 0.8) / graphWidth
    const scaleY = (height * 0.8) / graphHeight
    const targetZoom = Math.min(Math.max(Math.min(scaleX, scaleY), 0.1), 3)

    const centerX = (minX + maxX) / 2
    const centerY = (minY + maxY) / 2

    setCamera({
      x: -centerX,
      y: -centerY,
      zoom: targetZoom
    })
  }, [graphData])

  // Initial centering
  useEffect(() => {
    if (graphData.nodes.length > 0) {
      resetView()
    }
  }, [graphData.nodes.length, resetView])

  // Coordinate conversion helpers
  const screenToGraph = useCallback(
    (screenX: number, screenY: number) => {
      if (!canvasRef.current) return { x: 0, y: 0 }
      const rect = canvasRef.current.getBoundingClientRect()
      const centerX = rect.width / 2
      const centerY = rect.height / 2
      return {
        x: (screenX - rect.left - centerX) / camera.zoom - camera.x,
        y: (screenY - rect.top - centerY) / camera.zoom - camera.y
      }
    },
    [camera]
  )

  const graphToScreen = useCallback(
    (graphX: number, graphY: number, width: number, height: number) => {
      const centerX = width / 2
      const centerY = height / 2
      return {
        x: centerX + (graphX + camera.x) * camera.zoom,
        y: centerY + (graphY + camera.y) * camera.zoom
      }
    },
    [camera]
  )

  // Node hit test
  const findNodeAtPoint = useCallback(
    (screenX: number, screenY: number) => {
      const { x: gx, y: gy } = screenToGraph(screenX, screenY)
      for (let i = graphData.nodes.length - 1; i >= 0; i--) {
        const node = graphData.nodes[i]
        const dx = node.x - gx
        const dy = node.y - gy
        const hitRadius = (node.size + 6) / camera.zoom
        if (dx * dx + dy * dy <= hitRadius * hitRadius) {
          return node.id
        }
      }
      return null
    },
    [graphData.nodes, screenToGraph, camera.zoom]
  )

  // Render loop
  useEffect(() => {
    const canvas = canvasRef.current
    if (!canvas) return
    const ctx = canvas.getContext('2d')
    if (!ctx) return

    let animationFrameId: number

    const render = () => {
      const dpr = window.devicePixelRatio || 1
      const rect = canvas.getBoundingClientRect()
      const width = rect.width
      const height = rect.height

      if (canvas.width !== width * dpr || canvas.height !== height * dpr) {
        canvas.width = width * dpr
        canvas.height = height * dpr
      }

      ctx.save()
      ctx.scale(dpr, dpr)

      // Background
      ctx.fillStyle = isDarkMode ? '#09090b' : '#f8fafc'
      ctx.fillRect(0, 0, width, height)

      // Draw subtle grid dots
      const gridSize = 40 * camera.zoom
      if (gridSize > 15) {
        ctx.fillStyle = isDarkMode ? 'rgba(255, 255, 255, 0.05)' : 'rgba(0, 0, 0, 0.05)'
        const startX = ((camera.x * camera.zoom + width / 2) % gridSize) - gridSize
        const startY = ((camera.y * camera.zoom + height / 2) % gridSize) - gridSize
        for (let x = startX; x < width + gridSize; x += gridSize) {
          for (let y = startY; y < height + gridSize; y += gridSize) {
            ctx.beginPath()
            ctx.arc(x, y, 1.2, 0, Math.PI * 2)
            ctx.fill()
          }
        }
      }

      const nodeMap = new Map<string, (typeof graphData.nodes)[0]>()
      for (const node of graphData.nodes) {
        nodeMap.set(node.id, node)
      }

      // 1. Draw Edges
      for (const edge of graphData.edges) {
        const sourceNode = nodeMap.get(edge.source)
        const targetNode = nodeMap.get(edge.target)
        if (!sourceNode || !targetNode) continue

        const p1 = graphToScreen(sourceNode.x, sourceNode.y, width, height)
        const p2 = graphToScreen(targetNode.x, targetNode.y, width, height)

        const isHighlighted =
          selectedNode === edge.source ||
          selectedNode === edge.target ||
          hoveredNode === edge.source ||
          hoveredNode === edge.target

        ctx.beginPath()
        ctx.moveTo(p1.x, p1.y)
        ctx.lineTo(p2.x, p2.y)
        ctx.strokeStyle = isHighlighted
          ? isDarkMode
            ? '#38bdf8'
            : '#0284c7'
          : isDarkMode
            ? 'rgba(148, 163, 184, 0.25)'
            : 'rgba(148, 163, 184, 0.4)'
        ctx.lineWidth = isHighlighted ? 2.5 * camera.zoom : 1 * camera.zoom
        ctx.stroke()
      }

      // 2. Draw Nodes
      for (const node of graphData.nodes) {
        const pt = graphToScreen(node.x, node.y, width, height)
        const isSelected = selectedNode === node.id
        const isHovered = hoveredNode === node.id
        const radius = Math.max(node.size * camera.zoom, 4)

        // Outer glow/ring if selected or hovered
        if (isSelected || isHovered) {
          ctx.beginPath()
          ctx.arc(pt.x, pt.y, radius + 5, 0, Math.PI * 2)
          ctx.fillStyle = isSelected ? 'rgba(56, 189, 248, 0.3)' : 'rgba(255, 255, 255, 0.2)'
          ctx.fill()
          ctx.strokeStyle = isSelected ? '#38bdf8' : '#ffffff'
          ctx.lineWidth = 2
          ctx.stroke()
        }

        // Node Circle
        ctx.beginPath()
        ctx.arc(pt.x, pt.y, radius, 0, Math.PI * 2)
        ctx.fillStyle = node.color
        ctx.fill()
        ctx.strokeStyle = isDarkMode ? '#1e293b' : '#ffffff'
        ctx.lineWidth = 1.5
        ctx.stroke()

        // 3. Draw Node Labels
        const shouldDrawLabel = showNodeLabel || isSelected || isHovered
        if (shouldDrawLabel && (camera.zoom > 0.4 || isSelected || isHovered)) {
          const fontSize = Math.max(Math.min(12 * camera.zoom, 14), 10)
          ctx.font = `${isSelected ? '600' : '400'} ${fontSize}px Inter, sans-serif`
          ctx.textAlign = 'center'
          ctx.textBaseline = 'top'

          const textY = pt.y + radius + 4
          const text = node.label

          // Draw pill background for selected or hovered
          if (isSelected || isHovered) {
            const metrics = ctx.measureText(text)
            const padX = 6
            const padY = 2
            ctx.fillStyle = isDarkMode ? 'rgba(15, 23, 42, 0.85)' : 'rgba(255, 255, 255, 0.9)'
            ctx.strokeStyle = isDarkMode ? 'rgba(255, 255, 255, 0.2)' : 'rgba(0, 0, 0, 0.15)'
            ctx.lineWidth = 1
            ctx.beginPath()
            ctx.roundRect(
              pt.x - metrics.width / 2 - padX,
              textY - padY,
              metrics.width + padX * 2,
              fontSize + padY * 2,
              4
            )
            ctx.fill()
            ctx.stroke()
          }

          ctx.fillStyle = isDarkMode ? '#f1f5f9' : '#0f172a'
          ctx.fillText(text, pt.x, textY)
        }
      }

      ctx.restore()
    }

    render()
    return () => {
      if (animationFrameId) cancelAnimationFrame(animationFrameId)
    }
  }, [
    graphData,
    camera,
    selectedNode,
    hoveredNode,
    showNodeLabel,
    isDarkMode,
    graphToScreen
  ])

  // Mouse event handlers for Pan & Zoom
  const handleMouseDown = (e: React.MouseEvent<HTMLCanvasElement>) => {
    isDraggingRef.current = true
    hasMovedRef.current = false
    dragStartRef.current = { x: e.clientX, y: e.clientY }
    cameraStartRef.current = { x: camera.x, y: camera.y }
  }

  const handleMouseMove = (e: React.MouseEvent<HTMLCanvasElement>) => {
    if (isDraggingRef.current) {
      const dx = e.clientX - dragStartRef.current.x
      const dy = e.clientY - dragStartRef.current.y
      if (Math.abs(dx) > 3 || Math.abs(dy) > 3) {
        hasMovedRef.current = true
      }
      setCamera((prev) => ({
        ...prev,
        x: cameraStartRef.current.x + dx / prev.zoom,
        y: cameraStartRef.current.y + dy / prev.zoom
      }))
    } else {
      // Hover detection
      const foundNode = findNodeAtPoint(e.clientX, e.clientY)
      if (foundNode !== hoveredNode) {
        setHoveredNode(foundNode)
      }
    }
  }

  const handleMouseUp = (e: React.MouseEvent<HTMLCanvasElement>) => {
    if (!hasMovedRef.current) {
      // Click event
      const clickedNode = findNodeAtPoint(e.clientX, e.clientY)
      setSelectedNode(clickedNode, true)
    }
    isDraggingRef.current = false
  }

  const handleWheel = (e: React.WheelEvent<HTMLCanvasElement>) => {
    e.preventDefault()
    const zoomFactor = e.deltaY < 0 ? 1.15 : 0.85
    const newZoom = Math.min(Math.max(camera.zoom * zoomFactor, 0.05), 10)

    // Zoom centered on cursor position
    if (!canvasRef.current) return
    const rect = canvasRef.current.getBoundingClientRect()
    const mouseX = e.clientX - rect.left - rect.width / 2
    const mouseY = e.clientY - rect.top - rect.height / 2

    const zoomRatio = newZoom / camera.zoom
    setCamera((prev) => ({
      zoom: newZoom,
      x: prev.x - (mouseX / prev.zoom) * (1 - 1 / zoomRatio),
      y: prev.y - (mouseY / prev.zoom) * (1 - 1 / zoomRatio)
    }))
  }

  const zoomIn = () =>
    setCamera((c) => ({ ...c, zoom: Math.min(c.zoom * 1.25, 10) }))
  const zoomOut = () =>
    setCamera((c) => ({ ...c, zoom: Math.max(c.zoom / 1.25, 0.05) }))

  return (
    <div ref={containerRef} className="relative h-full w-full overflow-hidden select-none">
      {/* 2D Canvas Fallback Viewport */}
      <canvas
        ref={canvasRef}
        className="h-full w-full cursor-grab active:cursor-grabbing block"
        onMouseDown={handleMouseDown}
        onMouseMove={handleMouseMove}
        onMouseUp={handleMouseUp}
        onWheel={handleWheel}
      />

      {/* Top Banner: Inform user of 2D Canvas Mode and how to use WebGL */}
      <div className="absolute top-3 left-1/2 -translate-x-1/2 z-20 flex items-center gap-2.5 rounded-full border border-amber-500/30 bg-background/90 px-4 py-1.5 text-xs shadow-lg backdrop-blur-md">
        <AlertTriangle className="h-4 w-4 text-amber-500 shrink-0" />
        <span className="text-foreground/90 font-medium">
          2D Canvas Mode Active (WebGL hardware acceleration unavailable)
        </span>
        {onRetryWebGL && (
          <button
            onClick={onRetryWebGL}
            className="flex items-center gap-1 rounded-full bg-primary/10 hover:bg-primary/20 px-2.5 py-0.5 text-primary font-semibold transition"
          >
            <Sparkles className="h-3 w-3" />
            Try 3D WebGL
          </button>
        )}
      </div>

      {/* Top Left: Query Labels Selector */}
      <div className="absolute top-2 left-2 z-10 flex items-start gap-2">
        <GraphLabels />
      </div>

      {/* Bottom Left: Navigation & Zoom Toolbar */}
      <div className="bg-background/80 absolute bottom-3 left-3 z-10 flex flex-col gap-1 rounded-xl border p-1 backdrop-blur-lg shadow-md">
        <Button
          variant="ghost"
          size="icon"
          onClick={zoomIn}
          title="Zoom In"
          className="h-8 w-8"
        >
          <ZoomIn className="h-4 w-4" />
        </Button>
        <Button
          variant="ghost"
          size="icon"
          onClick={zoomOut}
          title="Zoom Out"
          className="h-8 w-8"
        >
          <ZoomOut className="h-4 w-4" />
        </Button>
        <Button
          variant="ghost"
          size="icon"
          onClick={resetView}
          title="Reset View"
          className="h-8 w-8"
        >
          <RotateCcw className="h-4 w-4" />
        </Button>
      </div>

      {/* Properties View on right panel */}
      {showPropertyPanel && (
        <div className="absolute top-2 right-2 z-10">
          <PropertiesView />
        </div>
      )}

      {/* Loading overlay */}
      {(isFetching || isLayoutComputing) && (
        <div className="bg-background/80 absolute inset-0 z-30 flex items-center justify-center">
          <div className="text-center">
            <div className="border-primary mx-auto mb-2 h-8 w-8 animate-spin rounded-full border-4 border-t-transparent" />
            <p className="text-sm font-medium">
              {isFetching ? 'Loading Graph Data...' : 'Computing Layout...'}
            </p>
          </div>
        </div>
      )}
    </div>
  )
}

export default CanvasGraphViewer
