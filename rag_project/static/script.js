document.addEventListener('DOMContentLoaded', () => {
    const queryInput = document.getElementById('queryInput');
    const askBtn = document.getElementById('askBtn');
    const resultsSection = document.getElementById('resultsSection');
    const answerText = document.getElementById('answerText');
    const contextList = document.getElementById('contextList');
    const topKRange = document.getElementById('topK');
    const topKVal = document.getElementById('topKVal');

    topKRange.addEventListener('input', () => {
        topKVal.innerText = topKRange.value;
    });

    const askQuestion = async () => {
        const question = queryInput.value.trim();
        if (!question) return;

        // UI Loading state
        askBtn.classList.add('loading');
        askBtn.disabled = true;
        
        try {
            const response = await fetch('/ask', {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json'
                },
                body: JSON.stringify({
                    question: question,
                    top_k: parseInt(topKRange.value)
                })
            });

            const data = await response.json();

            if (data.error) {
                alert(data.error);
                return;
            }

            // Display results
            answerText.innerText = data.answer;
            
            contextList.innerHTML = '';
            data.retrieved.forEach(res => {
                const item = document.createElement('div');
                item.className = 'context-item';
                item.innerHTML = `
                    <div class="score-tag">Similarity: ${res.score.toFixed(4)}</div>
                    <div class="context-data">${res.text}</div>
                `;
                contextList.appendChild(item);
            });

            resultsSection.classList.remove('hidden');
            resultsSection.scrollIntoView({ behavior: 'smooth' });

        } catch (error) {
            console.error('Error:', error);
            alert('Failed to connect to the server.');
        } finally {
            askBtn.classList.remove('loading');
            askBtn.disabled = false;
        }
    };

    askBtn.addEventListener('click', askQuestion);
    queryInput.addEventListener('keypress', (e) => {
        if (e.key === 'Enter') askQuestion();
    });
});
