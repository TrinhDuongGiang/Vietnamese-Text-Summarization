
import { useState } from 'react'
import axios from 'axios'
import './App.css'

function App() {
  const [text, setText] = useState('')
  const [mode, setMode] = useState('both')
  const [topK, setTopK] = useState('')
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

      // Keep the original API logic unchanged
      if (topK && (mode === 'extractive' || mode === 'both')) {
        payload.top_k = parseInt(topK)
      }

      const response = await axios.post(
        'http://localhost:8000/summarize',
        payload
      )
      setSummary(response.data)
    } catch (error) {
      console.error(error)
      setSummary({ error: 'Error occurred' })
    }
    setLoading(false)
  }

  const copySummary = async (content) => {
    try {
      await navigator.clipboard.writeText(content)
    } catch (error) {
      console.error('Unable to copy text:', error)
    }
  }

  return (
    <div className="app-shell">
      {/* Decorative background */}
      <div className="background-decoration">
        <span className="bubble bubble-one"></span>
        <span className="bubble bubble-two"></span>
        <span className="bubble bubble-three"></span>
        <span className="bubble bubble-four"></span>
        <span className="sparkle sparkle-one">✦</span>
        <span className="sparkle sparkle-two">✧</span>
        <span className="sparkle sparkle-three">✦</span>
        <span className="sparkle sparkle-four">✧</span>
      </div>

      {/* Navigation */}
      <header className="topbar">
        <div className="brand">
          <div className="brand-icon">✦</div>
          <span>LumiSum</span>
        </div>

        <nav className="nav-links">
          <a href="#summarizer" className="nav-link active">
            <span>✦</span> Tóm tắt văn bản
          </a>
          <a href="#about" className="nav-link">
            <span>ⓘ</span> Giới thiệu
          </a>
        </nav>

        <div className="topbar-right">
          <span className="language-pill">◎ Tiếng Việt</span>
          <div className="profile-icon">♙</div>
        </div>
      </header>

      {/* Hero */}
      <section className="hero">
        <div className="hero-content">
          <div className="hero-eyebrow">
            <span className="eyebrow-line"></span>
            AI-POWERED TEXT SUMMARIZATION
            <span className="eyebrow-line"></span>
          </div>

          <h1>
            Biến văn bản dài
            <span> thành ý chính</span>
          </h1>

          <p className="hero-description">
            Tóm tắt thông minh, tiết kiệm thời gian và nắm bắt thông tin dễ dàng.
          </p>

          <div className="hero-features">
            <span>✧ Nhanh chóng</span>
            <i>✦</i>
            <span>✧ Chính xác</span>
            <i>✦</i>
            <span>✧ Thông minh</span>
          </div>
        </div>
      </section>

      {/* Main workspace */}
      <main className="workspace" id="summarizer">
        <form onSubmit={handleSubmit}>
          {/* Mode selector */}
          <div className="mode-selector">
            <button
              type="button"
              className={`mode-option ${mode === 'extractive' ? 'selected' : ''}`}
              onClick={() => setMode('extractive')}
            >
              <span className="mode-icon">▤</span>
              Extractive
            </button>

            <button
              type="button"
              className={`mode-option ${mode === 'abstractive' ? 'selected' : ''}`}
              onClick={() => setMode('abstractive')}
            >
              <span className="mode-icon">✧</span>
              Abstractive
            </button>

            <button
              type="button"
              className={`mode-option ${mode === 'both' ? 'selected' : ''}`}
              onClick={() => setMode('both')}
            >
              <span className="mode-icon">✦</span>
              Both
            </button>
          </div>

          {/* Input section */}
          <section className="input-section">
            <div className="section-heading">
              <div className="heading-icon input-heading-icon">▤</div>
              <h2>Văn bản đầu vào</h2>
            </div>

            <div className="textarea-wrapper">
              <textarea
                id="text"
                value={text}
                onChange={(e) => setText(e.target.value)}
                placeholder="Nhập hoặc dán văn bản cần tóm tắt vào đây..."
                required
              />

              <div className="textarea-footer">
                <span>{text.length.toLocaleString('vi-VN')} ký tự</span>
                <button
                  type="button"
                  className="clear-button"
                  onClick={() => {
                    setText('')
                    setSummary({})
                  }}
                  disabled={!text}
                >
                  ✕ Xóa văn bản
                </button>
              </div>
            </div>

            {/* Options */}
            <div className="input-options">
              {(mode === 'extractive' || mode === 'both') && (
                <div className="top-k-control">
                  <span className="settings-icon">⚙</span>
                  <label htmlFor="topK">
                    Top K <span>(số câu trích xuất, để trống = tự động)</span>
                  </label>
                  <input
                    id="topK"
                    type="number"
                    value={topK}
                    onChange={(e) => setTopK(e.target.value)}
                    min="1"
                    placeholder="Auto"
                  />
                </div>
              )}

              <button
                type="submit"
                className="summarize-button"
                disabled={loading || !text.trim()}
              >
                {loading ? (
                  <>
                    <span className="loading-spinner"></span>
                    Đang tóm tắt...
                  </>
                ) : (
                  <>
                    <span className="button-sparkle">✦</span>
                    Tóm tắt văn bản
                    <span className="button-arrow">→</span>
                  </>
                )}
              </button>
            </div>
          </section>
        </form>

        {/* Results */}
        {Object.keys(summary).length > 0 && (
          <section className="results-section">
            <div className="results-heading">
              <div className="heading-icon results-heading-icon">▥</div>
              <div>
                <h2>Kết quả tóm tắt</h2>
                <p>Nội dung được xử lý bởi mô hình AI</p>
              </div>
            </div>

            {summary.error && (
              <div className="error-message">
                <span>!</span>
                {summary.error}
              </div>
            )}

            <div className="summary-grid">
              {summary.extractive && (
                <article className="summary-card extractive-card">
                  <div className="summary-card-header">
                    <div className="summary-title">
                      <div className="summary-icon extractive-icon">▤</div>
                      <h3>Extractive Summary</h3>
                    </div>

                    <button
                      type="button"
                      className="copy-button"
                      onClick={() => copySummary(summary.extractive)}
                    >
                      ▢ Sao chép
                    </button>
                  </div>

                  <p className="summary-text">{summary.extractive}</p>
                </article>
              )}

              {summary.abstractive && (
                <article className="summary-card abstractive-card">
                  <div className="summary-card-header">
                    <div className="summary-title">
                      <div className="summary-icon abstractive-icon">✦</div>
                      <h3>Abstractive Summary</h3>
                    </div>

                    <button
                      type="button"
                      className="copy-button"
                      onClick={() => copySummary(summary.abstractive)}
                    >
                      ▢ Sao chép
                    </button>
                  </div>

                  <p className="summary-text">{summary.abstractive}</p>
                </article>
              )}
            </div>
          </section>
        )}
      </main>

      {/* Footer */}
      <footer className="footer" id="about">
        <span className="footer-star">✦</span>
        <span>Powered by PhoBERT &amp; ViT5</span>
        <span className="footer-star">✦</span>
        <p>Intelligent Vietnamese Text Summarization</p>
      </footer>
    </div>
  )
}

export default App
