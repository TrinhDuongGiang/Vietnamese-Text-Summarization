
import { useState } from 'react'
import axios from 'axios'
import './App.css'

function App() {
  const [text, setText] = useState('')
  const [mode, setMode] = useState('both')
  const [summary, setSummary] = useState({})
  const [loading, setLoading] = useState(false)

  const handleSubmit = async (e) => {
    e.preventDefault()
    setLoading(true)

    try {
      const payload = {
        text,
        mode
      }

      const response = await axios.post(
        'http://localhost:8000/summarize',
        payload
      )

      setSummary(response.data)
    } catch (error) {
      console.error(error)
      setSummary({
        error: 'An error occurred. Please try again.'
      })
    } finally {
      setLoading(false)
    }
  }

  const copySummary = async (content) => {
    try {
      await navigator.clipboard.writeText(content)
    } catch (error) {
      console.error('Unable to copy text:', error)
    }
  }

  const wordCount = (content) => {
    return content.trim()
      ? content.trim().split(/\s+/).length
      : 0
  }

  return (
    <div className="app-shell">

      {/* Header */}

      <header className="page-header">
        <h1>
          Vietnamese News <span>Summarization</span>
        </h1>

        <p></p>
      </header>

      {/* Main Workspace */}

      <main className="workspace" id="summarizer">

        {/* Input Panel */}

        <section className="panel input-panel">

          <div className="panel-header">
            <div>
              <h2>Original Text</h2>
              <p>Enter the article you want to summarize.</p>
            </div>

            <span className="panel-badge">INPUT</span>
          </div>

          <form onSubmit={handleSubmit}>

            {/* Mode Selector */}

            <div className="mode-selector">
              <button
                type="button"
                className={`mode-option ${
                  mode === 'extractive' ? 'selected' : ''
                }`}
                onClick={() => setMode('extractive')}
              >
                Extractive
              </button>

              <button
                type="button"
                className={`mode-option ${
                  mode === 'abstractive' ? 'selected' : ''
                }`}
                onClick={() => setMode('abstractive')}
              >
                Abstractive
              </button>

              <button
                type="button"
                className={`mode-option ${
                  mode === 'both' ? 'selected' : ''
                }`}
                onClick={() => setMode('both')}
              >
                Both
              </button>
            </div>

            {/* Text Input */}

            <div className="textarea-wrapper">
              <textarea
                id="text"
                value={text}
                onChange={(e) => setText(e.target.value)}
                placeholder="Paste your Vietnamese news article here..."
                required
              />

              <div className="textarea-footer">
                <span>
                  {wordCount(text).toLocaleString('en-US')} words
                </span>

                <button
                  type="button"
                  className="clear-button"
                  onClick={() => {
                    setText('')
                    setSummary({})
                  }}
                  disabled={!text}
                >
                  Clear text
                </button>
              </div>
            </div>

            {/* Submit Button */}

            <div className="input-options">

              <button
                type="submit"
                className="summarize-button"
                disabled={loading || !text.trim()}
              >
                {loading ? (
                  <>
                    <span className="loading-spinner"></span>
                    Summarizing...
                  </>
                ) : (
                  <>
                    Summarize Text
                    <span className="button-arrow"></span>
                  </>
                )}
              </button>

            </div>

          </form>
        </section>

        {/* Output Panel */}

        <section className="panel output-panel">

          <div className="panel-header">
            <div>
              <h2>Summary</h2>
              <p>AI-generated summary of your article.</p>
            </div>

            <span className="panel-badge output-badge">OUTPUT</span>
          </div>

          {summary.error && (
            <div className="error-message">
              {summary.error}
            </div>
          )}

          <div className="summary-content">

            {summary.extractive && (
              <article className="summary-result">
                <div className="summary-card-header">
                  <h3>Extractive Summary</h3>

                  <button
                    type="button"
                    className="copy-button"
                    onClick={() => copySummary(summary.extractive)}
                  >
                    Copy
                  </button>
                </div>

                <p className="summary-text">
                  {summary.extractive}
                </p>

                <div className="summary-word-count">
                  {wordCount(summary.extractive)} words
                </div>
              </article>
            )}

            {summary.abstractive && (
              <article className="summary-result">
                <div className="summary-card-header">
                  <h3>Abstractive Summary</h3>

                  <button
                    type="button"
                    className="copy-button"
                    onClick={() => copySummary(summary.abstractive)}
                  >
                    Copy
                  </button>
                </div>

                <p className="summary-text">
                  {summary.abstractive}
                </p>

                <div className="summary-word-count">
                  {wordCount(summary.abstractive)} words
                </div>
              </article>
            )}

            {Object.keys(summary).length === 0 && (
              <div className="empty-state">
                <div className="empty-state-icon">Aa</div>

                <h3>Your summary will appear here</h3>

                <p>
                  Enter your Vietnamese news article and click
                  Summarize Text to get started.
                </p>
              </div>
            )}

          </div>

        </section>

      </main>

      {/* Simple Footer */}

    </div>
  )
}

export default App
