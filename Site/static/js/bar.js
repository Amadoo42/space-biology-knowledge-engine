document.addEventListener("DOMContentLoaded", function () {
  const ctx = document.getElementById('pubChart');
  if (ctx && window.chartData) {
    const years = Object.keys(window.chartData);
    const counts = Object.values(window.chartData);

    new Chart(ctx.getContext('2d'), {
      type: 'bar',
      data: {
        labels: years,
        datasets: [{
          label: 'Publications per Year',
          data: counts,
          backgroundColor: 'rgba(54, 162, 235, 0.7)',
          borderColor: 'rgba(54, 162, 235, 1)',
          borderWidth: 1
        }]
      },
      options: {
        responsive: true,
        scales: {
          y: {
            beginAtZero: true,
            ticks: { stepSize: 1 },
            title: {
              display: true,
              text: 'Number of Publications'
            }
          },
          x: {
            title: {
              display: true,
              text: 'Year'
            }
          }
        }
      }
    });
  }
});
