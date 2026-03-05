document.getElementById('diagnosisForm').addEventListener('submit', function(event) {
    event.preventDefault();

    const formData = new FormData(event.target);
    const payload = {};
    for (let [key, value] of formData.entries()) {
        payload[key] = value;
    }

    fetch('http://127.0.0.1:8000/predict', {
        method: 'POST',
        headers: {
            'Content-Type': 'application/json'
        },
        body: JSON.stringify(payload)
    })
    .then(response => {
        if (!response.ok) {
            throw new Error(`API Error: ${response.status}`);
        }
        return response.json();
    })
    .then(data => {
        const res = data.result;
        const diagnosis = res.diagnosis;
        const confidence = res.confidence;
        const confVal = parseFloat(confidence.replace('%', ''));

        // Determine class
        let className = 'error';
        if (diagnosis.includes('Normal')) {
            className = 'success';
        } else if (diagnosis.includes('Mild')) {
            className = 'warning';
        }

        document.getElementById('diagnosis').innerHTML = `<h3>Result: ${diagnosis}</h3>`;
        document.getElementById('diagnosis').className = className;

        document.getElementById('confidence').innerHTML = `<strong>Model Confidence:</strong> ${confidence}`;
        document.getElementById('progress').value = confVal;

        const probabilitiesDiv = document.getElementById('probabilities');
        probabilitiesDiv.innerHTML = '';
        for (let [label, prob] of Object.entries(res.detailed_probabilities)) {
            probabilitiesDiv.innerHTML += `<p><strong>${label}:</strong> ${prob}</p>`;
        }

        document.getElementById('result').classList.remove('hidden');
    })
    .catch(error => {
        alert(`Could not connect to the API. Ensure 'main.py' is running on port 8000. Error: ${error.message}`);
    });
});