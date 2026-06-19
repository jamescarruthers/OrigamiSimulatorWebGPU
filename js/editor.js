/**
 * Paper fold editor.
 *
 * Lets the user pick a paper size, then draw mountain/valley/cut crease lines
 * directly on the sheet. A lightweight constraint system snaps line endpoints
 * to the paper edges, existing creases, their intersections, and the mid /
 * third / quarter division points along any edge or crease. Every change is
 * fed straight back into the simulator (via the same SVG import path used for
 * loading files), so the folded 3D visualisation updates in real time.
 */

export function initEditor(globals) {

    var SVG_NS = 'http://www.w3.org/2000/svg';

    // Editor state --------------------------------------------------------
    var paper = { width: 200, height: 200 };       // paper size in mm
    var creases = [];                              // {x1,y1,x2,y2,type,angle}
    var currentType = 'mountain';                  // mountain | valley | cut
    var currentAngle = 180;                        // target fold angle (deg)
    var eraseMode = false;
    var isOpen = false;

    var snap = {
        endpoints: true,
        midpoints: true,
        thirds: true,
        quarters: true,
        intersections: true,
        onEdge: true,
        angle: false           // 15deg angle snap (also toggled by Shift)
    };

    var SNAP_TOL_PX = 12;       // snap radius in screen pixels

    // Drawing-in-progress state.
    var drawing = false;
    var startPt = null;         // {x,y} in paper coords
    var hoverPt = null;         // current (snapped) cursor point

    // DOM references (resolved on init).
    var svg, gPaper, gDivisions, gCreases, gOverlay;

    // ---------------------------------------------------------------------
    // Geometry helpers
    // ---------------------------------------------------------------------
    function paperEdges() {
        var w = paper.width, h = paper.height;
        return [
            { x1: 0, y1: 0, x2: w, y2: 0 },
            { x1: w, y1: 0, x2: w, y2: h },
            { x1: w, y1: h, x2: 0, y2: h },
            { x1: 0, y1: h, x2: 0, y2: 0 }
        ];
    }

    // All line segments the user can snap to: paper edges + drawn creases.
    function allSegments() {
        return paperEdges().concat(creases);
    }

    function dist2(ax, ay, bx, by) {
        var dx = ax - bx, dy = ay - by;
        return dx * dx + dy * dy;
    }

    // Nearest point on segment [a,b] to point p, returned with the squared
    // distance to p and the parameter t along the segment.
    function projectToSegment(px, py, seg) {
        var vx = seg.x2 - seg.x1, vy = seg.y2 - seg.y1;
        var len2 = vx * vx + vy * vy;
        var t = len2 === 0 ? 0 : ((px - seg.x1) * vx + (py - seg.y1) * vy) / len2;
        if (t < 0) t = 0; else if (t > 1) t = 1;
        var x = seg.x1 + t * vx, y = seg.y1 + t * vy;
        return { x: x, y: y, t: t, d2: dist2(px, py, x, y) };
    }

    // Intersection point of two segments, or null if they don't cross within
    // both segments' extents.
    function segmentIntersection(a, b) {
        var x1 = a.x1, y1 = a.y1, x2 = a.x2, y2 = a.y2;
        var x3 = b.x1, y3 = b.y1, x4 = b.x2, y4 = b.y2;
        var denom = (y4 - y3) * (x2 - x1) - (x4 - x3) * (y2 - y1);
        if (denom === 0) return null;
        var ua = ((x4 - x3) * (y1 - y3) - (y4 - y3) * (x1 - x3)) / denom;
        var ub = ((x2 - x1) * (y1 - y3) - (y2 - y1) * (x1 - x3)) / denom;
        if (ua < 0 || ua > 1 || ub < 0 || ub > 1) return null;
        return { x: x1 + ua * (x2 - x1), y: y1 + ua * (y2 - y1) };
    }

    // Discrete snap points that depend only on the geometry (corners,
    // endpoints, division points, intersections). Recomputed when creases or
    // paper size change. On-edge projection is handled separately/live.
    var staticSnapPoints = [];

    function divisionParams() {
        var ts = [];
        if (snap.midpoints) ts.push(0.5);
        if (snap.thirds) { ts.push(1 / 3); ts.push(2 / 3); }
        if (snap.quarters) { ts.push(0.25); ts.push(0.75); }
        return ts;
    }

    function rebuildSnapPoints() {
        var pts = [];
        var segs = allSegments();
        var ts = divisionParams();

        for (var i = 0; i < segs.length; i++) {
            var s = segs[i];
            if (snap.endpoints) {
                pts.push({ x: s.x1, y: s.y1, kind: 'endpoint' });
                pts.push({ x: s.x2, y: s.y2, kind: 'endpoint' });
            }
            for (var k = 0; k < ts.length; k++) {
                var t = ts[k];
                pts.push({
                    x: s.x1 + t * (s.x2 - s.x1),
                    y: s.y1 + t * (s.y2 - s.y1),
                    kind: 'division'
                });
            }
        }

        if (snap.intersections) {
            for (var a = 0; a < segs.length; a++) {
                for (var b = a + 1; b < segs.length; b++) {
                    var p = segmentIntersection(segs[a], segs[b]);
                    if (p) { p.kind = 'intersection'; pts.push(p); }
                }
            }
        }

        staticSnapPoints = pts;
        renderDivisions();
    }

    // Find the best snap target for a raw paper-space point, given the current
    // pixel->mm scale. Returns {x,y,kind} (kind 'free' when nothing snapped).
    function snapPoint(px, py, mmPerPx) {
        var tol = SNAP_TOL_PX * mmPerPx;
        var tol2 = tol * tol;
        var best = null, bestD2 = tol2;

        // Discrete points take priority over on-edge projection.
        for (var i = 0; i < staticSnapPoints.length; i++) {
            var sp = staticSnapPoints[i];
            var d2 = dist2(px, py, sp.x, sp.y);
            if (d2 < bestD2) { bestD2 = d2; best = sp; }
        }
        if (best) return { x: best.x, y: best.y, kind: best.kind };

        if (snap.onEdge) {
            var segs = allSegments();
            var bestProj = null, bestProjD2 = tol2;
            for (var j = 0; j < segs.length; j++) {
                var pr = projectToSegment(px, py, segs[j]);
                if (pr.d2 < bestProjD2) { bestProjD2 = pr.d2; bestProj = pr; }
            }
            if (bestProj) return { x: bestProj.x, y: bestProj.y, kind: 'edge' };
        }

        return { x: px, y: py, kind: 'free' };
    }

    // Constrain an endpoint to 15deg increments about the start point.
    function angleSnap(start, px, py) {
        var dx = px - start.x, dy = py - start.y;
        var len = Math.sqrt(dx * dx + dy * dy);
        if (len === 0) return { x: px, y: py };
        var ang = Math.atan2(dy, dx);
        var step = Math.PI / 12; // 15 degrees
        ang = Math.round(ang / step) * step;
        return { x: start.x + Math.cos(ang) * len, y: start.y + Math.sin(ang) * len };
    }

    // ---------------------------------------------------------------------
    // Coordinate conversion (screen <-> paper/SVG units)
    // ---------------------------------------------------------------------
    function clientToPaper(clientX, clientY) {
        var pt = svg.createSVGPoint();
        pt.x = clientX;
        pt.y = clientY;
        var ctm = svg.getScreenCTM();
        if (!ctm) return { x: 0, y: 0 };
        var p = pt.matrixTransform(ctm.inverse());
        return { x: p.x, y: p.y };
    }

    function mmPerPixel() {
        var ctm = svg.getScreenCTM();
        if (!ctm) return 1;
        // ctm.a is screen-pixels per SVG-unit along x; invert for mm/px.
        return ctm.a !== 0 ? 1 / ctm.a : 1;
    }

    // ---------------------------------------------------------------------
    // Rendering
    // ---------------------------------------------------------------------
    function colorForType(type) {
        if (type === 'mountain') return '#e74c3c';
        if (type === 'valley') return '#2980f0';
        if (type === 'cut') return '#16a085';
        return '#000000';
    }

    function setViewBox() {
        var margin = Math.max(paper.width, paper.height) * 0.08 + 5;
        svg.setAttribute('viewBox',
            (-margin) + ' ' + (-margin) + ' ' +
            (paper.width + 2 * margin) + ' ' + (paper.height + 2 * margin));
    }

    function strokeWidthMm() {
        return Math.max(paper.width, paper.height) / 250;
    }

    function renderPaper() {
        setViewBox();
        while (gPaper.firstChild) gPaper.removeChild(gPaper.firstChild);
        var rect = document.createElementNS(SVG_NS, 'rect');
        rect.setAttribute('x', 0);
        rect.setAttribute('y', 0);
        rect.setAttribute('width', paper.width);
        rect.setAttribute('height', paper.height);
        rect.setAttribute('fill', '#ffffff');
        rect.setAttribute('stroke', '#000000');
        rect.setAttribute('stroke-width', strokeWidthMm());
        gPaper.appendChild(rect);
    }

    function renderDivisions() {
        while (gDivisions.firstChild) gDivisions.removeChild(gDivisions.firstChild);
        var r = strokeWidthMm() * 1.6;
        for (var i = 0; i < staticSnapPoints.length; i++) {
            var sp = staticSnapPoints[i];
            if (sp.kind === 'endpoint') continue; // endpoints already visible as line ends
            var c = document.createElementNS(SVG_NS, 'circle');
            c.setAttribute('cx', sp.x);
            c.setAttribute('cy', sp.y);
            c.setAttribute('r', r);
            c.setAttribute('class', 'editorSnapDot ' + sp.kind);
            gDivisions.appendChild(c);
        }
    }

    function renderCreases() {
        while (gCreases.firstChild) gCreases.removeChild(gCreases.firstChild);
        var sw = strokeWidthMm();
        for (var i = 0; i < creases.length; i++) {
            var c = creases[i];
            var line = document.createElementNS(SVG_NS, 'line');
            line.setAttribute('x1', c.x1);
            line.setAttribute('y1', c.y1);
            line.setAttribute('x2', c.x2);
            line.setAttribute('y2', c.y2);
            line.setAttribute('stroke', colorForType(c.type));
            line.setAttribute('stroke-width', sw);
            line.setAttribute('stroke-linecap', 'round');
            if (c.type !== 'cut') {
                line.setAttribute('opacity', Math.max(0.15, c.angle / 180));
            }
            gCreases.appendChild(line);
        }
    }

    function clearOverlay() {
        while (gOverlay.firstChild) gOverlay.removeChild(gOverlay.firstChild);
    }

    function renderOverlay() {
        clearOverlay();
        var sw = strokeWidthMm();

        if (drawing && startPt && hoverPt) {
            var line = document.createElementNS(SVG_NS, 'line');
            line.setAttribute('x1', startPt.x);
            line.setAttribute('y1', startPt.y);
            line.setAttribute('x2', hoverPt.x);
            line.setAttribute('y2', hoverPt.y);
            line.setAttribute('stroke', colorForType(currentType));
            line.setAttribute('stroke-width', sw);
            line.setAttribute('stroke-dasharray', (sw * 2) + ' ' + (sw * 2));
            line.setAttribute('stroke-linecap', 'round');
            gOverlay.appendChild(line);
        }

        // Snap indicator at the cursor.
        if (hoverPt && hoverPt.kind && hoverPt.kind !== 'free') {
            var marker = document.createElementNS(SVG_NS, 'circle');
            marker.setAttribute('cx', hoverPt.x);
            marker.setAttribute('cy', hoverPt.y);
            marker.setAttribute('r', sw * 3);
            marker.setAttribute('class', 'editorSnapActive ' + hoverPt.kind);
            gOverlay.appendChild(marker);
        }
    }

    // ---------------------------------------------------------------------
    // Pointer interaction
    // ---------------------------------------------------------------------
    function resolveCursor(e, withAngleSnap) {
        var raw = clientToPaper(e.clientX, e.clientY);
        var snapped = snapPoint(raw.x, raw.y, mmPerPixel());
        if (withAngleSnap && drawing && startPt && (snap.angle || e.shiftKey)) {
            // Apply angle constraint, but still allow a strong point snap to win.
            if (snapped.kind === 'free') {
                var a = angleSnap(startPt, raw.x, raw.y);
                snapped = { x: a.x, y: a.y, kind: 'angle' };
            }
        }
        return snapped;
    }

    function onPointerDown(e) {
        if (e.button !== 0) return;
        e.preventDefault();
        var pt = resolveCursor(e, false);

        if (eraseMode) {
            eraseNear(pt);
            return;
        }

        drawing = true;
        startPt = pt;
        hoverPt = pt;
        renderOverlay();
    }

    function onPointerMove(e) {
        hoverPt = resolveCursor(e, true);
        renderOverlay();
    }

    function onPointerUp(e) {
        if (!drawing) return;
        var end = resolveCursor(e, true);
        drawing = false;

        var minLen = Math.max(paper.width, paper.height) / 200;
        if (startPt && dist2(startPt.x, startPt.y, end.x, end.y) > minLen * minLen) {
            creases.push({
                x1: startPt.x, y1: startPt.y,
                x2: end.x, y2: end.y,
                type: currentType,
                angle: currentAngle
            });
            rebuildSnapPoints();
            renderCreases();
            scheduleSimUpdate();
        }
        startPt = null;
        renderOverlay();
    }

    function eraseNear(pt) {
        var tol = SNAP_TOL_PX * mmPerPixel() * 1.5;
        var bestIdx = -1, bestD2 = tol * tol;
        for (var i = 0; i < creases.length; i++) {
            var pr = projectToSegment(pt.x, pt.y, creases[i]);
            if (pr.d2 < bestD2) { bestD2 = pr.d2; bestIdx = i; }
        }
        if (bestIdx >= 0) {
            creases.splice(bestIdx, 1);
            rebuildSnapPoints();
            renderCreases();
            scheduleSimUpdate();
        }
    }

    // ---------------------------------------------------------------------
    // Feed the design into the simulator
    // ---------------------------------------------------------------------
    function buildSVGString() {
        var sw = strokeWidthMm();
        var parts = [];
        parts.push('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ' +
            paper.width + ' ' + paper.height + '">');

        function lineTag(x1, y1, x2, y2, stroke, opacity) {
            var o = opacity === undefined ? '' : ' opacity="' + opacity + '"';
            return '<line x1="' + x1 + '" y1="' + y1 + '" x2="' + x2 +
                '" y2="' + y2 + '" stroke="' + stroke + '"' + o +
                ' stroke-width="' + sw + '"/>';
        }

        var edges = paperEdges();
        for (var i = 0; i < edges.length; i++) {
            var e = edges[i];
            parts.push(lineTag(e.x1, e.y1, e.x2, e.y2, '#000000'));
        }
        if (creases.length === 0) {
            // No creases: emit a flat facet diagonal (yellow = "F") so the paper
            // survives the importer's all-border-face removal and renders as a
            // flat sheet, rather than leaving the previous model on screen.
            parts.push(lineTag(0, 0, paper.width, paper.height, '#ffff00'));
        }
        for (var j = 0; j < creases.length; j++) {
            var c = creases[j];
            var stroke, opacity;
            if (c.type === 'mountain') { stroke = '#ff0000'; opacity = c.angle / 180; }
            else if (c.type === 'valley') { stroke = '#0000ff'; opacity = c.angle / 180; }
            else { stroke = '#00ff00'; opacity = undefined; } // cut
            parts.push(lineTag(c.x1, c.y1, c.x2, c.y2, stroke, opacity));
        }
        parts.push('</svg>');
        return parts.join('');
    }

    var simUpdateTimer = null;
    function scheduleSimUpdate() {
        if (simUpdateTimer) clearTimeout(simUpdateTimer);
        simUpdateTimer = setTimeout(applyToSimulator, 120);
    }

    function applyToSimulator() {
        simUpdateTimer = null;
        var svgString = buildSVGString();
        var dataUrl = 'data:image/svg+xml;base64,' + btoa(svgString);
        globals.filename = 'editor';
        globals.extension = 'svg';
        globals.url = null;
        globals.pattern.loadSVG(dataUrl, false);
    }

    // ---------------------------------------------------------------------
    // Toolbar wiring
    // ---------------------------------------------------------------------
    function syncTypeButtons() {
        $('.editorTypeBtn').removeClass('active');
        if (eraseMode) {
            $('#editorErase').addClass('active');
        } else {
            $('#editorType_' + currentType).addClass('active');
        }
        // Fold angle only relevant for mountain/valley.
        var showAngle = !eraseMode && currentType !== 'cut';
        $('#editorAngleRow').css('visibility', showAngle ? 'visible' : 'hidden');
    }

    function applyPaperSize() {
        var w = parseFloat($('#editorPaperW').val());
        var h = parseFloat($('#editorPaperH').val());
        if (!isFinite(w) || w <= 0) w = paper.width;
        if (!isFinite(h) || h <= 0) h = paper.height;
        paper.width = w;
        paper.height = h;
        renderPaper();
        rebuildSnapPoints();
        renderCreases();
        renderOverlay();
        scheduleSimUpdate();
    }

    function bindToolbar() {
        $('#editorPaperW').val(paper.width);
        $('#editorPaperH').val(paper.height);
        $('#editorApplySize').click(function (e) { e.preventDefault(); applyPaperSize(); });
        $('#editorPaperW, #editorPaperH').on('change', applyPaperSize);

        $('.editorPreset').click(function (e) {
            e.preventDefault();
            var w = $(this).data('w'), h = $(this).data('h');
            $('#editorPaperW').val(w);
            $('#editorPaperH').val(h);
            applyPaperSize();
        });

        $('#editorType_mountain, #editorType_valley, #editorType_cut').click(function (e) {
            e.preventDefault();
            eraseMode = false;
            currentType = this.id.replace('editorType_', '');
            syncTypeButtons();
        });
        $('#editorErase').click(function (e) {
            e.preventDefault();
            eraseMode = true;
            syncTypeButtons();
        });

        $('#editorAngle').on('input change', function () {
            var v = parseFloat($(this).val());
            if (isFinite(v)) {
                currentAngle = Math.max(0, Math.min(180, v));
                $('#editorAngleVal').text(currentAngle + '°');
            }
        });

        var snapMap = {
            editorSnapEndpoints: 'endpoints',
            editorSnapMid: 'midpoints',
            editorSnapThirds: 'thirds',
            editorSnapQuarters: 'quarters',
            editorSnapInter: 'intersections',
            editorSnapEdge: 'onEdge',
            editorSnapAngle: 'angle'
        };
        Object.keys(snapMap).forEach(function (id) {
            var key = snapMap[id];
            $('#' + id).prop('checked', snap[key]).on('change', function () {
                snap[key] = $(this).prop('checked');
                rebuildSnapPoints();
            });
        });

        $('#editorUndo').click(function (e) {
            e.preventDefault();
            if (creases.length) {
                creases.pop();
                rebuildSnapPoints();
                renderCreases();
                scheduleSimUpdate();
            }
        });
        $('#editorClear').click(function (e) {
            e.preventDefault();
            creases = [];
            rebuildSnapPoints();
            renderCreases();
            renderOverlay();
            scheduleSimUpdate();
        });
        $('#editorClose').click(function (e) { e.preventDefault(); close(); });
    }

    // ---------------------------------------------------------------------
    // Open / close
    // ---------------------------------------------------------------------
    function open() {
        if (isOpen) return;
        isOpen = true;
        globals.navMode = 'editor';
        $('#svgViewer').hide();
        $('#editor').addClass('editorOpen');
        // Keep the simulation running so folds update live.
        if (!globals.simulationRunning) globals.model.resume();
        renderPaper();
        rebuildSnapPoints();
        renderCreases();
        renderOverlay();
        // viewBox / CTM are only valid once shown.
        setViewBox();
        // Center the 3D model in the area to the right of the panel.
        updateViewOffset();
    }

    function close() {
        if (!isOpen) return;
        isOpen = false;
        globals.navMode = 'simulation';
        $('#editor').removeClass('editorOpen');
        if (globals.threeView) globals.threeView.setViewOffset(0);
    }

    function updateViewOffset() {
        if (!isOpen || !globals.threeView) return;
        var w = $('#editor').outerWidth();
        globals.threeView.setViewOffset(w);
    }

    // ---------------------------------------------------------------------
    // Init
    // ---------------------------------------------------------------------
    function init() {
        svg = document.getElementById('editorSvg');
        if (!svg) {
            console.warn('editor: #editorSvg not found');
            return;
        }
        gPaper = document.createElementNS(SVG_NS, 'g');
        gDivisions = document.createElementNS(SVG_NS, 'g');
        gCreases = document.createElementNS(SVG_NS, 'g');
        gOverlay = document.createElementNS(SVG_NS, 'g');
        svg.appendChild(gPaper);
        svg.appendChild(gDivisions);
        svg.appendChild(gCreases);
        svg.appendChild(gOverlay);

        svg.addEventListener('pointerdown', onPointerDown);
        svg.addEventListener('pointermove', onPointerMove);
        // Listen on window for up so a release outside the svg still ends a line.
        window.addEventListener('pointerup', function (e) {
            if (isOpen) onPointerUp(e);
        });

        bindToolbar();
        bindResizer();
        syncTypeButtons();
        $('#editorAngle').val(currentAngle);
        $('#editorAngleVal').text(currentAngle + '°');
    }

    // Drag the right edge of the panel to resize it. The 3D view re-centers to
    // match as the panel grows or shrinks.
    function bindResizer() {
        var handle = document.getElementById('editorResizer');
        if (!handle) return;
        var dragging = false;

        function onMove(e) {
            if (!dragging) return;
            var min = 300;
            var max = Math.max(min, window.innerWidth * 0.7);
            var w = Math.max(min, Math.min(max, e.clientX));
            $('#editor').css('width', w + 'px');
            updateViewOffset();
        }
        function onUp() {
            if (!dragging) return;
            dragging = false;
            document.body.style.cursor = '';
            window.removeEventListener('pointermove', onMove);
            window.removeEventListener('pointerup', onUp);
        }
        handle.addEventListener('pointerdown', function (e) {
            e.preventDefault();
            dragging = true;
            document.body.style.cursor = 'col-resize';
            window.addEventListener('pointermove', onMove);
            window.addEventListener('pointerup', onUp);
        });
    }

    init();

    return {
        open: open,
        close: close,
        isOpen: function () { return isOpen; }
    };
}
