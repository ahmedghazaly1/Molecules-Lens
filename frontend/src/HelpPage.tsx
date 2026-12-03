import type { ReactNode } from "react";

type HelpWorkspace = "generate" | "draw" | "lens" | "train";

const guides = [
  {
    workspace: "generate",
    title: "Generate or import molecules",
    description: <>Choose a model stage and batch size, then select <strong>Generate</strong>. To use your own structures, paste a SMILES string or upload a CSV under <strong>Import molecules</strong>.</>,
    action: "Open Generate",
  },
  {
    workspace: "draw",
    title: "Draw or edit a structure",
    description: <>Sketch a molecule in Draw, or open a candidate in Generate and choose <strong>Edit in Draw</strong>. Select <strong>Analyze molecule</strong> to open the result in Lens. If you started with a candidate, Lens compares the original and your edit.</>,
    action: "Open Draw",
  },
  {
    workspace: "lens",
    title: "Inspect a molecule",
    description: <>Open a candidate in Generate and select <strong>Inspect in Lens</strong>. In Lens, switch between the property and alert tabs to see the explanation and any highlighted parts of the structure.</>,
    action: "Open Lens",
  },
  {
    workspace: "train",
    title: "Monitor a training run",
    description: <>Use <strong>Run configuration</strong> to choose a training stage. Check <strong>Current run</strong> for progress, and use <strong>Stop run</strong> if you need to cancel.</>,
    action: "Open Training",
  },
] satisfies { workspace: HelpWorkspace; title: string; description: ReactNode; action: string }[];

const questions = [
  {
    question: "Why is generation taking so long?",
    answer: <>Large batches can take longer because candidates are screened before they appear. Try a smaller <strong>Batch size</strong> under <strong>Generation setup</strong> for your next request.</>,
  },
  {
    question: "Why is the candidate library empty?",
    answer: <>If a batch has loaded but the library says <strong>No matching molecules</strong>, select <strong>Reset</strong> under <strong>Refine results</strong> to clear your filters.</>,
  },
  {
    question: "What format should my import use?",
    answer: <>Paste one SMILES string, such as <code>CCO</code>, or upload a CSV with a column named <code>SMILES</code> and one structure per row. If an import reports errors, check the listed rows and correct them before importing again.</>,
  },
  {
    question: "Why does Lens ask me to select a molecule?",
    answer: <>Open a generated or imported candidate in <strong>Generate</strong> and choose <strong>Inspect in Lens</strong>. You can also send a structure directly from Draw with <strong>Analyze molecule</strong>.</>,
  },
  {
    question: "What does “Pred. pIC50” mean?",
    answer: <>It is the model’s estimate of pIC50, a measure of how much of a compound is needed to reach 50% inhibition in an assay. Experimental testing is needed to measure activity.</>,
  },
  {
    question: "What should I do if a request fails?",
    answer: <>Check the error message for a specific fix. If the app cannot reach the server, check your connection and retry. If the error persists, share the message and the action you took with whoever maintains your MoleculeLens instance.</>,
  },
];

export function HelpPage({ onNavigate }: { onNavigate: (workspace: HelpWorkspace) => void }) {
  return (
    <main className="page-content">
      <div className="page-heading">
        <div>
          <h1>Help</h1>
          <p>Find your next step or troubleshoot a problem in MoleculeLens.</p>
        </div>
      </div>

      <div className="help-content">
        <section aria-labelledby="help-guides">
          <h2 id="help-guides">Workspace guides</h2>
          <div className="help-guides">
            {guides.map(({ workspace, title, description, action }) => (
              <article className="surface-card panel help-guide" key={workspace}>
                <h3>{title}</h3>
                <p>{description}</p>
                <button type="button" className="secondary" onClick={() => onNavigate(workspace)}>
                  {action} <span aria-hidden="true">→</span>
                </button>
              </article>
            ))}
          </div>
        </section>

        <section aria-labelledby="help-questions">
          <h2 id="help-questions">Frequently asked questions</h2>
          <div className="surface-card help-questions">
            {questions.map(({ question, answer }) => (
              <details key={question}>
                <summary>{question}</summary>
                <p>{answer}</p>
              </details>
            ))}
          </div>
        </section>
      </div>
    </main>
  );
}
