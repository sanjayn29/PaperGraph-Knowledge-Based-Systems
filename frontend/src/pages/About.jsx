import { CheckCircle2, XCircle } from 'lucide-react'
import { Card, CardBody, CardHeader, Collapsible, Disclaimer, PageHeader } from '../components/common'

const EXTENSIONS = [
  ['SE-TGN & Temporal Graph', 'Base methodology', 'Trained on thousands of timestamped papers', 'GRU node memory + time encoding trained on the uploaded corpus; used for ranking only after passing chronological validation'],
  ['CREF & GIC', 'Base methodology', 'Multi-dimension rubric + hypothesis generation', 'Gemini-powered CREF scores & structured insight generation'],
  ['Quantitative Evaluation', 'Base methodology', 'AUC, AP, P@10, Recall@10, Hits@10, NDCG@10', 'Leakage-free new-link evaluation comparing Random, Common Neighbours, Graph, Semantic, GCN, SE-TGN and the app ranking on the same pairs'],
  ['1. Research Gap Detection', 'Our contribution', 'Not implemented', 'Multi-factor gap scoring (semantic, structural, temporal, cross-domain)'],
  ['2. Evidence / Provenance', 'Our contribution', 'Not implemented', 'Traceable paper citations, graph topology evidence and strength scores'],
  ['3. Human-in-the-Loop Feedback', 'Our contribution', 'Static ranking only', 'Interactive ratings (Useful, High Value, Irrelevant, Save) + personalized re-ranking'],
  ['4. Cross-Domain Discovery', 'Our contribution', 'Not implemented', 'Multi-discipline domain classification & interdisciplinary synergy scoring'],
  ['5. Interactive Research Assistant', 'Our contribution', 'Not implemented', 'Context-grounded conversational agent with anti-hallucination guardrails'],
]

export default function About() {
  return (
    <>
      <PageHeader title="About PaperGraph" description="A simplified GNN–LLM research discovery framework for small paper collections." />
      <div className="space-y-6">
        <Disclaimer title="Academic honesty disclaimer">
          This system identifies potentially interesting relationships within the uploaded research papers.{' '}
          <strong>It does not prove that a relationship is scientifically novel or that the generated research direction is experimentally validated.</strong>{' '}
          Results are exploratory and intended for ideation purposes only. All scores and insights should be reviewed by domain experts before informing any research decision.
        </Disclaimer>

        <div className="grid gap-6 md:grid-cols-2">
          <Card>
            <CardHeader title="What this system does" icon={CheckCircle2} />
            <CardBody>
              <ul className="list-disc space-y-1.5 pl-5 text-sm text-gray-700 dark:text-gray-300">
                <li>Accepts 5–10 uploaded research PDFs as input</li>
                <li>Extracts concepts/keywords from each paper</li>
                <li>Builds a co-occurrence knowledge graph (NetworkX)</li>
                <li>Orders co-occurrence events by publication year and trains SE-TGN; its scores enter the ranking only if it beats simple baselines on a held-out later year</li>
                <li>Ranks candidate concept pairs with an uncalibrated score from graph metrics + semantic similarity (+ SE-TGN / GCN only when validated)</li>
                <li>Uses an LLM (Gemini) to evaluate top candidates on four dimensions (CREF-style)</li>
                <li>Generates research insights including questions and a hypothesis (GIC-style)</li>
                <li>Saves results to local JSON history files</li>
              </ul>
            </CardBody>
          </Card>
          <Card>
            <CardHeader title="What this system does not do" icon={XCircle} />
            <CardBody>
              <ul className="list-disc space-y-1.5 pl-5 text-sm text-gray-700 dark:text-gray-300">
                <li>Train a Temporal Graph Network on thousands of papers</li>
                <li>Predict future keyword links with validated AUC/AP/P@K/NDCG@K scores</li>
                <li>Guarantee scientific novelty of any connection</li>
                <li>Replace peer review or expert domain judgment</li>
                <li>Prove that generated hypotheses are correct</li>
              </ul>
              <p className="mt-3 text-sm font-medium text-gray-900 dark:text-gray-100">
                Never interpret a score here as “proven novelty” or “scientific validation.”
              </p>
            </CardBody>
          </Card>
        </div>

        <Card>
          <CardHeader title="Base paper methodology vs. our five extensions" />
          <div className="overflow-x-auto">
            <table className="w-full min-w-[640px] text-left text-sm">
              <thead className="text-xs text-gray-500 dark:text-gray-400">
                <tr className="border-b border-gray-200 dark:border-gray-800">
                  <th className="px-5 py-2 font-medium">Component</th>
                  <th className="px-5 py-2 font-medium">Category</th>
                  <th className="px-5 py-2 font-medium">Base paper (KBS 2025)</th>
                  <th className="px-5 py-2 font-medium">PaperGraph</th>
                </tr>
              </thead>
              <tbody>
                {EXTENSIONS.map(([c, cat, base, ours]) => (
                  <tr key={c} className="border-b border-gray-100 last:border-0 dark:border-gray-800/60">
                    <td className="px-5 py-2.5 font-medium text-gray-900 dark:text-gray-100">{c}</td>
                    <td className="px-5 py-2.5 text-gray-600 dark:text-gray-300">{cat}</td>
                    <td className="px-5 py-2.5 text-gray-600 dark:text-gray-300">{base}</td>
                    <td className="px-5 py-2.5 text-gray-600 dark:text-gray-300">{ours}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <p className="px-5 py-3 text-xs text-gray-500 dark:text-gray-400">
            Reference: “Uncovering novel scientific insights with a synergistic GNN-LLM framework”, Knowledge-Based Systems, 2025.
          </p>
        </Card>

        <div className="grid gap-6 md:grid-cols-3">
          {[
            ['Interface & API', ['React + Vite + Tailwind CSS', 'FastAPI + Uvicorn + Pydantic', 'Recharts, react-force-graph']],
            ['Graph & machine learning', ['PyTorch (SE-TGN)', 'PyTorch Geometric (GCN, optional)', 'sentence-transformers (all-MiniLM-L6-v2)', 'NetworkX, scikit-learn']],
            ['LLM & extraction', ['PyMuPDF (PDF processing)', 'Google Gemini via google-genai', 'Model set by GEMINI_MODEL']],
          ].map(([title, items]) => (
            <Card key={title}>
              <CardHeader title={title} />
              <CardBody>
                <ul className="list-disc space-y-1 pl-5 text-sm text-gray-700 dark:text-gray-300">
                  {items.map((i) => (
                    <li key={i}>{i}</li>
                  ))}
                </ul>
              </CardBody>
            </Card>
          ))}
        </div>

        <Card>
          <CardHeader title="Language requirements" />
          <CardBody className="space-y-2 text-sm text-gray-700 dark:text-gray-300">
            <p>
              <strong className="text-emerald-700 dark:text-emerald-400">Use:</strong> “potential research connection”, “candidate research direction”,
              “potentially underexplored relationship”, “model-generated hypothesis”.
            </p>
            <p>
              <strong className="text-red-700 dark:text-red-400">Never use:</strong> “guaranteed novel discovery”, “guaranteed scientific breakthrough”,
              “scientifically proven hypothesis”, “definitely novel”.
            </p>
          </CardBody>
        </Card>

        <Collapsible title={<span className="text-sm font-medium">License & attribution</span>}>
          <p className="text-sm text-gray-700 dark:text-gray-300">
            PaperGraph is a B.Tech academic project. It is inspired by but not affiliated with or a reproduction of the base paper. All
            LLM-generated content is clearly labeled as model-generated. No commercial use intended. Sentence-transformers model:
            all-MiniLM-L6-v2 (Apache 2.0 license). NetworkX: BSD license.
          </p>
        </Collapsible>
      </div>
    </>
  )
}
