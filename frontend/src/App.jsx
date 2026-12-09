import { lazy } from 'react'
import { Navigate, Route, Routes } from 'react-router-dom'
import { AppLayout } from './layouts/AppLayout'

// Pages are lazy-loaded so the graph/chart libraries only download when needed.
const Dashboard = lazy(() => import('./pages/Dashboard'))
const Upload = lazy(() => import('./pages/Upload'))
const History = lazy(() => import('./pages/History'))
const About = lazy(() => import('./pages/About'))
const NotFound = lazy(() => import('./pages/NotFound'))
const AnalysisLayout = lazy(() => import('./pages/analysis/AnalysisLayout'))
const Insights = lazy(() => import('./pages/analysis/Insights'))
const Predictions = lazy(() => import('./pages/analysis/Predictions'))
const ResearchGaps = lazy(() => import('./pages/analysis/ResearchGaps'))
const CrossDomain = lazy(() => import('./pages/analysis/CrossDomain'))
const Evidence = lazy(() => import('./pages/analysis/Evidence'))
const Assistant = lazy(() => import('./pages/analysis/Assistant'))
const KnowledgeGraph = lazy(() => import('./pages/analysis/KnowledgeGraph'))
const Temporal = lazy(() => import('./pages/analysis/Temporal'))
const Evaluation = lazy(() => import('./pages/analysis/Evaluation'))
const Papers = lazy(() => import('./pages/analysis/Papers'))
const Technical = lazy(() => import('./pages/analysis/Technical'))

export default function App() {
  return (
    <Routes>
      <Route element={<AppLayout />}>
        <Route index element={<Dashboard />} />
        <Route path="upload" element={<Upload />} />
        <Route path="history" element={<History />} />
        <Route path="about" element={<About />} />
        <Route path="analysis/:analysisId" element={<AnalysisLayout />}>
          <Route index element={<Navigate to="insights" replace />} />
          <Route path="insights" element={<Insights />} />
          <Route path="predictions" element={<Predictions />} />
          <Route path="gaps" element={<ResearchGaps />} />
          <Route path="cross-domain" element={<CrossDomain />} />
          <Route path="evidence" element={<Evidence />} />
          <Route path="assistant" element={<Assistant />} />
          <Route path="graph" element={<KnowledgeGraph />} />
          <Route path="temporal" element={<Temporal />} />
          <Route path="evaluation" element={<Evaluation />} />
          <Route path="papers" element={<Papers />} />
          <Route path="technical" element={<Technical />} />
        </Route>
        <Route path="*" element={<NotFound />} />
      </Route>
    </Routes>
  )
}
