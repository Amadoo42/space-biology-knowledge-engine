// Wait for the entire HTML document to be loaded and parsed
document.addEventListener('DOMContentLoaded', () => {

  // --- Dropdown filter logic ---
  const filterButton = document.getElementById('filterBtn');
  const filterDropdown = document.getElementById('filterDropdown');

  if (filterButton) {
    const toggleDropdown = () => {
      filterDropdown.classList.toggle('show');
    };
    filterButton.addEventListener('click', toggleDropdown);
  }

  // Close the dropdown if clicking outside of it
  window.onclick = function(event) {
    if (!event.target.closest('#filterBtn')) {
      if (filterDropdown && filterDropdown.classList.contains('show')) {
        if (!event.target.closest('.dropdown-menu')) {
          filterDropdown.classList.remove('show');
        }
      }
    }
  };

  // --- Chart generation logic ---
  const chartCanvas = document.getElementById('publicationYearChart');

  // Only proceed if the canvas element exists on the page
  if (chartCanvas) {
    // 1. Read the JSON data string from the 'data-chart-data' attribute
    const chartDataString = chartCanvas.dataset.chartData;

    // 2. Parse the JSON string into a JavaScript object
    const chartData = JSON.parse(chartDataString);
    
    // 3. Prepare data for Chart.js
    const years = Object.keys(chartData).sort();
    const counts = years.map(year => chartData[year]);

    // 4. Create the chart
    new Chart(chartCanvas, {
      type: 'bar',
      data: {
        labels: years,
        datasets: [{
          label: '# of Publications',
          data: counts,
          backgroundColor: 'rgba(0, 99, 177, 0.6)',
          borderColor: 'rgba(0, 99, 177, 1)',
          borderWidth: 1
        }]
      },
      options: {
        responsive: true,
        plugins: {
          legend: { display: false },
          tooltip: {
            callbacks: {
              title: (tooltipItems) => `Year: ${tooltipItems[0].label}`,
              label: (context) => {
                let label = context.dataset.label || '';
                if (label) {
                  label += ': ';
                }
                if (context.parsed.y !== null) {
                  label += context.parsed.y;
                }
                return label;
              }
            }
          }
        },
        scales: {
          y: {
            beginAtZero: true,
            ticks: { stepSize: 1 },
            title: { display: true, text: 'Number of Publications' }
          },
          x: {
            title: { display: true, text: 'Year' }
          }
        }
      }
    });
  }
});