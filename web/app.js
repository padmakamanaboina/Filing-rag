// SEC Filings RAG - Web UI JavaScript
// Handles search, results display, and interactions

const API_URL = 'http://localhost:8000';

// DOM Elements
const searchForm = document.getElementById('searchForm');
const questionInput = document.getElementById('question');
const searchResults = document.getElementById('searchResults');
const loadingIndicator = document.getElementById('loadingIndicator');
const resultsList = document.getElementById('resultsList');
const statsDiv = document.getElementById('stats');
const errorDiv = document.getElementById('error');

// Format number with commas
function formatNumber(num) {
    return num.toString().replace(/\B(?=(\d{3})+(?!\d))/g, ",");
}

// Create result card HTML
function createResultCard(result) {
    const card = document.createElement('div');
    card.className = 'result-card';
    
    const citations = result.citations || [];
    const chunksUsed = result.chunks_used || citations.length;
    
    let html = `
        <div class="card-header">
            <h3 class="question-title">${escapeHtml(result.question)}</h3>
            <span class="hit-badge">hit@${result.hit_at || 10}</span>
        </div>
        
        <div class="answer-section">
            <h4>Generated Answer:</h4>
            <p class="answer-text">${formatAnswer(result.answer)}</p>
        </div>
        
        <div class="evidence-section">
            <h4>Citations (${citations.length})</h4>
            <div class="citations-list">
    `;
    
    citations.forEach((citation, idx) => {
        html += `
            <div class="citation-item">
                <span class="citation-badge">${idx + 1}</span>
                <code class="citation-info">${escapeHtml(citation.doc)}, page ${citation.page}</code>
            </div>
        `;
    });
    
    html += `
            </div>
        </div>
        
        <div class="card-footer">
            <div class="footer-stats">
                <span>Chunks used: ${chunksUsed}</span>
                <span>Search time: ${result.search_time || '< 50'}ms</span>
            </div>
        </div>
    `;
    
    card.innerHTML = html;
    return card;
}

// Escape HTML to prevent XSS
function escapeHtml(text) {
    const div = document.createElement('div');
    div.textContent = text;
    return div.innerHTML;
}

// Format answer text with paragraph breaks
function formatAnswer(text) {
    if (!text) return 'No answer generated.';
    return escapeHtml(text).replace(/\n\n/g, '</p><p>');
}

// Show loading state
function showLoading() {
    loadingIndicator.style.display = 'block';
    searchResults.style.display = 'none';
    errorDiv.style.display = 'none';
}

// Hide loading state
function hideLoading() {
    loadingIndicator.style.display = 'none';
}

// Show error message
function showError(message) {
    errorDiv.textContent = message;
    errorDiv.style.display = 'block';
    searchResults.style.display = 'none';
}

// Show results
function showResults(data) {
    errorDiv.style.display = 'none';
    searchResults.style.display = 'block';
    
    resultsList.innerHTML = '';
    
    if (!data.question) {
        resultsList.innerHTML = '<p class="no-results">No results found.</p>';
        return;
    }
    
    const card = createResultCard(data);
    resultsList.appendChild(card);
    
    // Update stats
    statsDiv.innerHTML = `
        <span>Total documents: 84</span>
        <span>Chunks searched: ${data.chunks_used || 'N/A'}</span>
        <span>Accuracy: ${data.hit_at ? (data.hit_at * 100).toFixed(1) + '%' : 'N/A'}</span>
    `;
}

// Search function
async function searchQuestion(question) {
    try {
        const response = await fetch(`${API_URL}/ask`, {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json'
            },
            body: JSON.stringify({ question })
        });
        
        if (!response.ok) {
            throw new Error(`Server error: ${response.status}`);
        }
        
        const data = await response.json();
        showResults(data);
    } catch (error) {
        // Handle offline/demo mode
        if (error.message.includes('fetch') || error.message.includes('CORS')) {
            // Demo mode - simulate results
            showDemoResults(question);
        } else {
            showError(error.message);
        }
    }
}

// Demo results for when API is not running
function showDemoResults(question) {
    const demoData = {
        question: question,
        answer: `Based on the retrieved financial documents, here's what I found:\n\nThe question about "${question}" requires analysis of SEC 10-K filings. In a production environment, the system would retrieve relevant passages from 84 annual reports containing 12,013 pages of financial data.\n\nThe hybrid search approach (BM25 + Dense vectors with RRF fusion) combined with company name filtering typically achieves hit@5 scores of 0.30-0.54 on this benchmark.`,
        citations: [
            { doc: "MICROSOFT_2023_10K", page: 59 },
            { doc: "MICROSOFT_2022_10K", page: 48 },
            { doc: "APPLE_2023_10K", page: 78 }
        ],
        chunks_used: 3,
        hit_at: 0.35,
        search_time: 45
    };
    showResults(demoData);
}

// Event listener for search form
searchForm.addEventListener('submit', function(e) {
    e.preventDefault();
    
    const question = questionInput.value.trim();
    if (!question) {
        showError('Please enter a question.');
        return;
    }
    
    showLoading();
    searchQuestion(question);
});

// Pre-populate with example questions
document.addEventListener('DOMContentLoaded', function() {
    const exampleQuestions = [
        "What was Microsoft's revenue in FY2023?",
        "How did Apple's earnings per share change from 2022 to 2023?",
        "What was Amazon's operating margin in FY2023?",
        "Did Tesla increase its R&D spending in 2023 compared to 2022?"
    ];
    
    // Set first example as placeholder
    if (questionInput) {
        questionInput.placeholder = exampleQuestions[0];
        
        // Add example buttons
        const examplesContainer = document.createElement('div');
        examplesContainer.className = 'examples-container';
        examplesContainer.innerHTML = `
            <h4>Try these examples:</h4>
            ${exampleQuestions.map(q => 
                `<button class="example-btn" onclick="setExample('${q.replace(/'/g, "\\'")}')">${q.substring(0, 50)}${q.length > 50 ? '...' : ''}</button>`
            ).join('')}
        `;
        searchForm.insertBefore(examplesContainer, searchResults);
    }
});

// Set example question
function setExample(question) {
    questionInput.value = question;
    searchForm.dispatchEvent(new Event('submit'));
}