% Improved real-time circle detector with edge-support filtering
% Requires: Image Processing Toolbox (+ Webcam Support if using webcam)
clear; clc;

%% ===== TUNABLES =====
resizeFactor     = 0.6;        % process at 50% of original resolution (speed vs accuracy)
frameSkip        = 1;          % process every frame (set to 2 to process every other frame)
radiusRange      = [12 120];    % expected circle radii in ORIGINAL pixels (narrow this down)
objectPolarity   = 'dark';   % 'bright' for light circles on dark bg, 'dark' otherwise
sensitivity      = 0.88;       % imfindcircles sensitivity (0..1), lower => fewer false positives
edgeThreshold    = 0.20;        % imfindcircles edge threshold (0..1), higher ignores weak/partial edges
minMetric        = 0.10;       % minimum returned metric from imfindcircles to consider
supportThreshold = 0.50;       % fraction of circumference that must be detected as edge
Ntheta           = 64;         % number of samples along circumference to check edge support
seCloseRadius    = 2;          % morphological closing radius for edges

%% ===== Setup video input and player =====
cam = webcam();                    % or webcam(2) if you have multiple
player = vision.VideoPlayer('Name','Circle Detector');

disp('Running. Press Ctrl+C to stop.');

frameCount = 0;
try
    while true
        frame = snapshot(cam);
        frameCount = frameCount + 1;
        if mod(frameCount, frameSkip) ~= 0
            step(player, frame);
            continue;
        end

        % === Preprocess on smaller image for speed ===
        small = imresize(frame, resizeFactor);
        graySmall = rgb2gray(small);
        % remove salt/pepper & small speckle noise
        graySmall = medfilt2(graySmall, [3 3]);
        % improve local contrast (helps weak edges)
        graySmall = adapthisteq(graySmall, 'ClipLimit', 0.02);

        % make an edge image for the post-filter support test
        edges = edge(graySmall, 'Canny');                    % fast automatic thresholds
        edges = imclose(edges, strel('disk', seCloseRadius));% close small gaps
        edges = bwmorph(edges, 'thin', 1);                   % thin to one-pixel wide edges

        % adjust radius range to small image
        rRangeSmall = max(1, round(radiusRange * resizeFactor));

        % === Detect circles (Hough) ===
        [centersSmall, radiiSmall, metric] = imfindcircles( ...
            graySmall, rRangeSmall, ...
            'ObjectPolarity', objectPolarity, ...
            'Sensitivity', sensitivity, ...
            'EdgeThreshold', edgeThreshold);

        % === Post-filter detections by edge support around circumference ===
        accepted = false(size(centersSmall,1),1);
        for i = 1:size(centersSmall,1)
            if metric(i) < minMetric
                continue;
            end
            cx = centersSmall(i,1);  % x (col)
            cy = centersSmall(i,2);  % y (row)
            r  = radiiSmall(i);

            theta = linspace(0, 2*pi, Ntheta);
            xs = round(cx + r * cos(theta));   % columns
            ys = round(cy + r * sin(theta));   % rows

            valid = xs >= 1 & xs <= size(edges,2) & ys >= 1 & ys <= size(edges,1);
            if sum(valid) < Ntheta*0.5
                continue; % too many sample points out-of-bounds (circle partially outside frame)
            end

            idx = sub2ind(size(edges), ys(valid), xs(valid));
            support = sum(edges(idx)) / numel(idx);  % fraction of circumference that is an edge

            if support >= supportThreshold
                accepted(i) = true;
            end
        end

        % === Draw accepted circles back onto original frame scale ===
        outFrame = frame;
        if any(accepted)
            centersAccepted = centersSmall(accepted, :) / resizeFactor;
            radiiAccepted   = radiiSmall(accepted) / resizeFactor;
            circlesToDraw = [centersAccepted radiiAccepted];
            outFrame = insertShape(outFrame, 'Circle', circlesToDraw, 'LineWidth', 3, 'Color', 'green');
        end

        step(player, outFrame);
    end

catch ME
    % Clean up on Ctrl+C or error
    disp('Stopping detector and cleaning up.');
    try clear cam; end
    try release(player); end
end
