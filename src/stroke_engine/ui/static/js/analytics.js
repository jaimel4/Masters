/**
 * Analytics Dashboard JavaScript
 * Fetches KPI data, trends, funnel plots, SPC charts, and alerts
 * Uses Plotly.js for visualization
 */

class AnalyticsDashboard {
    constructor() {
        this.currentTrendKpi = 'dtn';
        this.currentSpcKpi = 'dtn';
        this.currentSpcChart = 'cusum';
        this.data = {
            kpis: null,
            trends: {},
            funnel: null,
            spc: null,
            alerts: null
        };
        // Map API KPI names to display names
        this.kpiApiNames = {
            'dtn': 'dtn',
            'connection_latency': 'connection_latency',
            'tpa_rate': 'tpa_rate',
            'override_rate': 'override_rate'
        };
    }

    async initialize() {
        this.setupEventListeners();
        await this.loadAllData();
    }

    setupEventListeners() {
        // Trend KPI selector
        const trendSelect = document.getElementById('trendKpiSelect');
        if (trendSelect) {
            trendSelect.addEventListener('change', (e) => {
                this.currentTrendKpi = e.target.value;
                this.renderTrendChart();
            });
        }

        // SPC KPI selector
        const spcSelect = document.getElementById('spcKpiSelect');
        if (spcSelect) {
            spcSelect.addEventListener('change', (e) => {
                this.currentSpcKpi = e.target.value;
                this.loadSpcData();
            });
        }

        // SPC chart type buttons
        const cusumBtn = document.getElementById('spcCusumBtn');
        const ewmaBtn = document.getElementById('spcEwmaBtn');

        if (cusumBtn) {
            cusumBtn.addEventListener('click', () => {
                this.currentSpcChart = 'cusum';
                cusumBtn.classList.add('active');
                ewmaBtn.classList.remove('active');
                this.renderSpcChart();
            });
        }

        if (ewmaBtn) {
            ewmaBtn.addEventListener('click', () => {
                this.currentSpcChart = 'ewma';
                ewmaBtn.classList.add('active');
                cusumBtn.classList.remove('active');
                this.renderSpcChart();
            });
        }
    }

    showLoading() {
        document.getElementById('loadingState').style.display = 'block';
        document.getElementById('emptyState').style.display = 'none';
        document.getElementById('analyticsContent').style.display = 'none';
    }

    showEmpty() {
        document.getElementById('loadingState').style.display = 'none';
        document.getElementById('emptyState').style.display = 'block';
        document.getElementById('analyticsContent').style.display = 'none';
    }

    showContent() {
        document.getElementById('loadingState').style.display = 'none';
        document.getElementById('emptyState').style.display = 'none';
        document.getElementById('analyticsContent').style.display = 'block';
    }

    async loadAllData() {
        this.showLoading();

        try {
            // Load KPIs, funnel, and alerts in parallel
            const [kpis, funnel, alerts] = await Promise.all([
                this.fetchData('/api/v1/analytics/kpis'),
                this.fetchData('/api/v1/analytics/funnel').catch(() => null),
                this.fetchData('/api/v1/analytics/alerts').catch(() => [])
            ]);

            this.data.kpis = kpis;
            this.data.funnel = funnel;
            this.data.alerts = alerts;

            // Check if we have any data by looking at actual KPI counts
            const hasData = kpis && (
                kpis.door_to_decision?.count > 0 ||
                kpis.connection_latency?.count > 0 ||
                kpis.tpa_rate?.denominator > 0 ||
                kpis.override_rate?.denominator > 0
            );

            if (!hasData) {
                this.showEmpty();
                return;
            }

            // Load trends for all KPIs (each needs its own request with kpi param)
            const kpiNames = ['dtn', 'connection_latency', 'tpa_rate', 'override_rate'];
            const trendResults = await Promise.all(
                kpiNames.map(kpi =>
                    this.fetchData(`/api/v1/analytics/trends?kpi=${kpi}&period=monthly`)
                        .catch(() => [])
                )
            );
            kpiNames.forEach((kpi, i) => {
                this.data.trends[kpi] = trendResults[i];
            });

            // Load SPC data (depends on KPI selection)
            await this.loadSpcData();

            // Render all components
            this.renderKpiCards();
            this.renderTrendChart();
            this.renderFunnelPlot();
            this.renderSpcChart();
            this.renderAlerts();
            this.renderBenchmarkTable();

            this.showContent();

        } catch (error) {
            console.error('Error loading analytics data:', error);
            this.showEmpty();
        }
    }

    async loadSpcData() {
        try {
            const spc = await this.fetchData(`/api/v1/analytics/spc?kpi=${this.currentSpcKpi}&chart=${this.currentSpcChart}`);
            this.data.spc = spc;
            this.renderSpcChart();
        } catch (error) {
            console.error('Error loading SPC data:', error);
        }
    }

    async fetchData(url) {
        const response = await fetch(url);
        if (!response.ok) {
            throw new Error(`Failed to fetch ${url}: ${response.statusText}`);
        }
        return await response.json();
    }

    renderKpiCards() {
        const kpis = this.data.kpis;
        if (!kpis) return;

        // Door-to-Decision
        this.renderKpiCard(
            'kpiDoorToDecision',
            kpis.door_to_decision?.median,
            60,
            'min',
            false,
            kpis.door_to_decision?.count
        );

        // Connection Latency
        this.renderKpiCard(
            'kpiConnectionLatency',
            kpis.connection_latency?.median,
            5,
            'min',
            false,
            kpis.connection_latency?.count
        );

        // tPA Rate (API returns 0-1, convert to %)
        this.renderKpiCard(
            'kpiTpaRate',
            kpis.tpa_rate?.rate != null ? kpis.tpa_rate.rate * 100 : null,
            10,
            '%',
            true,
            kpis.tpa_rate?.denominator
        );

        // Override Rate (API returns 0-1, convert to %)
        this.renderKpiCard(
            'kpiOverrideRate',
            kpis.override_rate?.rate != null ? kpis.override_rate.rate * 100 : null,
            20,
            '%',
            false,
            kpis.override_rate?.denominator
        );
    }

    renderKpiCard(elementId, value, target, unit, higherIsBetter, count) {
        const card = document.getElementById(elementId);
        if (!card) return;

        const valueDiv = card.querySelector('.kpi-value');
        const statusDiv = card.querySelector('.kpi-status');

        if (value === null || value === undefined) {
            valueDiv.textContent = '--';
            statusDiv.textContent = 'No data';
            statusDiv.className = 'kpi-status';
            card.className = 'kpi-card';
            return;
        }

        // Format value
        const displayValue = unit === '%' ? `${value.toFixed(1)}%` : `${value.toFixed(1)} ${unit}`;
        valueDiv.textContent = displayValue;

        // Determine traffic light color
        let ratio;
        if (higherIsBetter) {
            ratio = value / target;
        } else {
            ratio = target / value;
        }

        let color, statusText;
        if (ratio >= 1.0) {
            color = 'green';
            statusText = 'Meets target';
        } else if (ratio >= 0.67) {
            color = 'amber';
            statusText = 'Close to target';
        } else {
            color = 'red';
            statusText = 'Below target';
        }

        statusDiv.textContent = `${statusText} (n=${count || 0})`;
        statusDiv.className = `kpi-status status-${color}`;
        card.className = `kpi-card kpi-${color}`;
    }

    renderTrendChart() {
        const trends = this.data.trends;
        const kpi = this.currentTrendKpi;

        if (!trends || !trends[kpi]) {
            document.getElementById('trendChart').innerHTML = '<p style="text-align: center; color: #64748b;">No trend data available</p>';
            return;
        }

        const data = trends[kpi];
        const periods = data.map(d => d.period);
        // Convert rates (0-1) to percentages for display
        const isRate = kpi === 'tpa_rate' || kpi === 'override_rate';
        const values = data.map(d => isRate ? (d.value * 100) : d.value);

        // Get target value for this KPI
        const targets = {
            dtn: 60,
            connection_latency: 5,
            tpa_rate: 10,
            override_rate: 20
        };
        const target = targets[kpi];

        // Create traces
        const traces = [
            {
                x: periods,
                y: values,
                type: 'scatter',
                mode: 'lines+markers',
                name: 'Actual',
                line: { color: '#3b82f6', width: 2 },
                marker: { size: 8 }
            }
        ];

        // Add target line
        if (target) {
            traces.push({
                x: periods,
                y: Array(periods.length).fill(target),
                type: 'scatter',
                mode: 'lines',
                name: 'Target',
                line: { color: '#dc2626', width: 2, dash: 'dash' }
            });
        }

        const layout = {
            margin: { l: 60, r: 20, t: 20, b: 60 },
            xaxis: { title: 'Period' },
            yaxis: { title: this.getKpiLabel(kpi) },
            showlegend: true,
            legend: { x: 0, y: 1.1, orientation: 'h' },
            hovermode: 'x unified'
        };

        Plotly.newPlot('trendChart', traces, layout, { responsive: true });
    }

    renderFunnelPlot() {
        const funnel = this.data.funnel;

        if (!funnel || !funnel.facilities || funnel.facilities.length === 0) {
            document.getElementById('funnelChart').innerHTML = '<p style="text-align: center; color: #64748b;">No funnel plot data available</p>';
            return;
        }

        const facilities = funnel.facilities;
        const controlLimits = funnel.control_limits || [];

        // Facility scatter
        const facilityTrace = {
            x: facilities.map(f => f.volume),
            y: facilities.map(f => f.oe_ratio || 0),
            mode: 'markers',
            type: 'scatter',
            name: 'Facilities',
            text: facilities.map(f => `${f.facility}<br>Volume: ${f.volume}<br>O/E: ${(f.oe_ratio || 0).toFixed(2)}`),
            hoverinfo: 'text',
            marker: {
                size: 10,
                color: facilities.map(f => {
                    const ratio = f.oe_ratio || 0;
                    if (ratio > 1.2) return '#dc2626';
                    if (ratio < 0.8) return '#10b981';
                    return '#3b82f6';
                })
            }
        };

        const traces = [facilityTrace];

        // Add control limit curves
        controlLimits.forEach(cl => {
            traces.push({
                x: cl.volumes,
                y: cl.upper_limits,
                mode: 'lines',
                type: 'scatter',
                name: `${(cl.confidence * 100).toFixed(1)}% UCL`,
                line: { dash: 'dash', color: '#f59e0b' },
                hoverinfo: 'skip'
            });

            traces.push({
                x: cl.volumes,
                y: cl.lower_limits,
                mode: 'lines',
                type: 'scatter',
                name: `${(cl.confidence * 100).toFixed(1)}% LCL`,
                line: { dash: 'dash', color: '#f59e0b' },
                hoverinfo: 'skip'
            });
        });

        // Overall rate line
        if (funnel.overall_rate !== null && funnel.overall_rate !== undefined) {
            const maxVolume = Math.max(...facilities.map(f => f.volume));
            traces.push({
                x: [0, maxVolume],
                y: [1, 1],
                mode: 'lines',
                type: 'scatter',
                name: 'Expected',
                line: { color: '#64748b', width: 2 },
                hoverinfo: 'skip'
            });
        }

        const layout = {
            margin: { l: 60, r: 20, t: 20, b: 60 },
            xaxis: { title: 'Volume (number of cases)' },
            yaxis: { title: 'Observed / Expected Ratio' },
            showlegend: true,
            legend: { x: 0, y: 1.1, orientation: 'h' },
            hovermode: 'closest'
        };

        Plotly.newPlot('funnelChart', traces, layout, { responsive: true });
    }

    renderSpcChart() {
        const spc = this.data.spc;

        if (!spc || !spc.observations || spc.observations.length === 0) {
            document.getElementById('spcChart').innerHTML = '<p style="text-align: center; color: #64748b;">No SPC data available</p>';
            return;
        }

        const indices = spc.observations.map((_, i) => i + 1);
        const observations = spc.observations;

        let traces = [];

        if (this.currentSpcChart === 'cusum' && spc.cusum) {
            const cusum = spc.cusum;

            traces = [
                {
                    x: indices,
                    y: cusum.upper_cusum,
                    mode: 'lines',
                    name: 'CUSUM Upper',
                    line: { color: '#3b82f6', width: 2 }
                },
                {
                    x: indices,
                    y: cusum.lower_cusum,
                    mode: 'lines',
                    name: 'CUSUM Lower',
                    line: { color: '#10b981', width: 2 }
                }
            ];

            // Add control limits
            traces.push({
                x: indices,
                y: Array(indices.length).fill(cusum.h),
                mode: 'lines',
                name: 'Control Limit (h)',
                line: { color: '#dc2626', width: 2, dash: 'dash' }
            });

            traces.push({
                x: indices,
                y: Array(indices.length).fill(-cusum.h),
                mode: 'lines',
                name: 'Control Limit (-h)',
                line: { color: '#dc2626', width: 2, dash: 'dash' },
                showlegend: false
            });

            // Highlight signal points
            if (cusum.signals && cusum.signals.length > 0) {
                const signalX = cusum.signals.map(i => i + 1);
                const signalY = cusum.signals.map(i => cusum.upper_cusum[i]);

                traces.push({
                    x: signalX,
                    y: signalY,
                    mode: 'markers',
                    name: 'Signals',
                    marker: { size: 12, color: '#dc2626', symbol: 'x' }
                });
            }

        } else if (this.currentSpcChart === 'ewma' && spc.ewma) {
            const ewma = spc.ewma;

            traces = [
                {
                    x: indices,
                    y: ewma.ewma_values,
                    mode: 'lines+markers',
                    name: 'EWMA',
                    line: { color: '#3b82f6', width: 2 },
                    marker: { size: 6 }
                },
                {
                    x: indices,
                    y: ewma.ucl,
                    mode: 'lines',
                    name: 'Upper Control Limit',
                    line: { color: '#dc2626', width: 2, dash: 'dash' }
                },
                {
                    x: indices,
                    y: ewma.lcl,
                    mode: 'lines',
                    name: 'Lower Control Limit',
                    line: { color: '#dc2626', width: 2, dash: 'dash' }
                },
                {
                    x: indices,
                    y: Array(indices.length).fill(ewma.target),
                    mode: 'lines',
                    name: 'Target',
                    line: { color: '#64748b', width: 1 }
                }
            ];

            // Highlight alert points
            if (ewma.alerts && ewma.alerts.length > 0) {
                const alertX = ewma.alerts.map(i => i + 1);
                const alertY = ewma.alerts.map(i => ewma.ewma_values[i]);

                traces.push({
                    x: alertX,
                    y: alertY,
                    mode: 'markers',
                    name: 'Alerts',
                    marker: { size: 12, color: '#dc2626', symbol: 'x' }
                });
            }
        }

        const layout = {
            margin: { l: 60, r: 20, t: 20, b: 60 },
            xaxis: { title: 'Observation Number' },
            yaxis: { title: this.getKpiLabel(this.currentSpcKpi) },
            showlegend: true,
            legend: { x: 0, y: 1.1, orientation: 'h' },
            hovermode: 'x unified'
        };

        Plotly.newPlot('spcChart', traces, layout, { responsive: true });
    }

    renderAlerts() {
        const alerts = this.data.alerts;
        const container = document.getElementById('alertsList');

        if (!container) return;

        if (!alerts || alerts.length === 0) {
            container.innerHTML = '<p style="text-align: center; color: #64748b; padding: 1rem;">No active alerts</p>';
            return;
        }

        container.innerHTML = alerts.map(alert => `
            <div class="alert-item alert-${alert.severity}">
                <span class="alert-badge badge-${alert.severity}">${alert.severity}</span>
                <div class="alert-content">
                    <div class="alert-title">${this.getKpiLabel(alert.kpi_name)}</div>
                    <div class="alert-message">${alert.message}</div>
                </div>
                <div class="alert-date">${alert.changepoint_date || ''}</div>
            </div>
        `).join('');
    }

    renderBenchmarkTable() {
        const kpis = this.data.kpis;
        const tbody = document.getElementById('benchmarkTableBody');

        if (!tbody || !kpis) return;

        const benchmarks = [
            {
                kpi: 'Door-to-Decision',
                value: kpis.door_to_decision?.median,
                gwtg: 60,
                ssnap: 60,
                higherIsBetter: false
            },
            {
                kpi: 'tPA Rate',
                value: kpis.tpa_rate?.rate,
                gwtg: 10,
                ssnap: 12,
                higherIsBetter: true
            }
        ];

        tbody.innerHTML = benchmarks.map(b => {
            const meetsGwtg = this.meetsTarget(b.value, b.gwtg, b.higherIsBetter);
            const meetsSsnap = this.meetsTarget(b.value, b.ssnap, b.higherIsBetter);

            return `
                <tr>
                    <td>${b.kpi}</td>
                    <td>${b.value !== null && b.value !== undefined ? b.value.toFixed(1) : '--'}</td>
                    <td>${b.gwtg}${b.kpi.includes('Rate') ? '%' : ' min'}</td>
                    <td>${b.ssnap}${b.kpi.includes('Rate') ? '%' : ' min'}</td>
                    <td>
                        <span class="benchmark-status ${meetsGwtg ? 'status-met' : 'status-unmet'}">
                            ${meetsGwtg ?
                                '<svg fill="currentColor" viewBox="0 0 20 20"><path fill-rule="evenodd" d="M16.707 5.293a1 1 0 010 1.414l-8 8a1 1 0 01-1.414 0l-4-4a1 1 0 011.414-1.414L8 12.586l7.293-7.293a1 1 0 011.414 0z" clip-rule="evenodd"/></svg>' :
                                '<svg fill="currentColor" viewBox="0 0 20 20"><path fill-rule="evenodd" d="M4.293 4.293a1 1 0 011.414 0L10 8.586l4.293-4.293a1 1 0 111.414 1.414L11.414 10l4.293 4.293a1 1 0 01-1.414 1.414L10 11.414l-4.293 4.293a1 1 0 01-1.414-1.414L8.586 10 4.293 5.707a1 1 0 010-1.414z" clip-rule="evenodd"/></svg>'
                            }
                            GWTG-S
                        </span>
                        /
                        <span class="benchmark-status ${meetsSsnap ? 'status-met' : 'status-unmet'}">
                            ${meetsSsnap ?
                                '<svg fill="currentColor" viewBox="0 0 20 20"><path fill-rule="evenodd" d="M16.707 5.293a1 1 0 010 1.414l-8 8a1 1 0 01-1.414 0l-4-4a1 1 0 011.414-1.414L8 12.586l7.293-7.293a1 1 0 011.414 0z" clip-rule="evenodd"/></svg>' :
                                '<svg fill="currentColor" viewBox="0 0 20 20"><path fill-rule="evenodd" d="M4.293 4.293a1 1 0 011.414 0L10 8.586l4.293-4.293a1 1 0 111.414 1.414L11.414 10l4.293 4.293a1 1 0 01-1.414 1.414L10 11.414l-4.293 4.293a1 1 0 01-1.414-1.414L8.586 10 4.293 5.707a1 1 0 010-1.414z" clip-rule="evenodd"/></svg>'
                            }
                            SSNAP
                        </span>
                    </td>
                </tr>
            `;
        }).join('');
    }

    meetsTarget(value, target, higherIsBetter) {
        if (value === null || value === undefined) return false;
        return higherIsBetter ? value >= target : value <= target;
    }

    getKpiLabel(kpi) {
        const labels = {
            dtn: 'Door-to-Decision (min)',
            door_to_needle: 'Door-to-Needle (min)',
            connection_latency: 'Connection Latency (min)',
            tpa_rate: 'tPA Rate (%)',
            override_rate: 'Override Rate (%)'
        };
        return labels[kpi] || kpi;
    }
}

// Initialize dashboard when DOM is ready
document.addEventListener('DOMContentLoaded', function() {
    const dashboard = new AnalyticsDashboard();
    dashboard.initialize();
});
