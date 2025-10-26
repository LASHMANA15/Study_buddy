// This function runs when the webpage has finished loading
document.addEventListener('DOMContentLoaded', function() {
    
    // Fetch data from our new API endpoint
    fetch('/api/dashboard-data')
        .then(response => response.json()) // Convert the response to JSON
        .then(data => {
            // This is where we get the actual data
            console.log('Data received from backend:', data);

            // Update the HTML elements with the new data
            document.getElementById('total-hours').textContent = data.totalHours + ' hours';
            document.getElementById('golden-hour').textContent = data.goldenHour;
            document.getElementById('sessions-week').textContent = data.sessionsWeek;
        })
        .catch(error => {
            console.error('Error fetching data:', error);
        });

});