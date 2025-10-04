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
          backgroundColor: 'rgba(10, 132, 255, 0.7)', // NASA Blue bars
          borderColor: 'rgba(10, 132, 255, 1)',
          borderWidth: 1,
          hoverBackgroundColor: 'rgba(10, 132, 255, 0.9)'
        }]
      },
      options: {
        responsive: true,
        plugins: {
          legend: {
            labels: {
              color: '#CCD0D7' // Off-white legend text
            }
          },
          tooltip: {
            backgroundColor: '#000000', // solid black tooltip
            titleColor: '#0A84FF',
            bodyColor: '#CCD0D7'
          }
        },
        layout: {
          padding: 10
        },
        scales: {
          y: {
            beginAtZero: true,
            ticks: { 
              stepSize: 1,
              color: '#CCD0D7'
            },
            grid: {
              color: 'rgba(255, 255, 255, 0.1)'
            },
            title: {
              display: true,
              text: 'Number of Publications',
              color: '#0A84FF'
            }
          },
          x: {
            ticks: {
              color: '#CCD0D7'
            },
            grid: {
              color: 'rgba(255, 255, 255, 0.05)'
            },
            title: {
              display: true,
              text: 'Year',
              color: '#0A84FF'
            }
          }
        },
        backgroundColor: '#000000' // solid black chart background
      }
    });

    // Also make the canvas itself black
    ctx.style.backgroundColor = '#000000';
  }
});
