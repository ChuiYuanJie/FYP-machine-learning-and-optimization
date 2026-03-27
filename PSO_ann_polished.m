%% === Step 1: Load Best ANN Model ===
load('loop_ann_fitnet_model_xtwr6.mat');   
net = best_model.net;
input_settings  = best_model.input_settings;
target_settings = best_model.target_settings;

%% === Step 2: Define Discrete Options & Constants ===
cap_options = [1, 10, 100];    % nF
vol_options = [80, 90, 100];   % V

% Define Constants for the Case (Example: Case 4 - Stainless Steel)
mat_const = 4;        % SS
dia_const = 300;      % Lab electrode diameter
thick_const = 400;    % Workpiece thickness

%% === Step 3: Define Bounds for PSO ===
% Variables: [Cap_Index, Vol_Index, FeedRate, RPM]
% Note: We use 0.5 to 3.5 so that round() gives us 1, 2, or 3 fairly.
lb_pso = [0.5, 0.5, 2, 200];
ub_pso = [3.5, 3.5, 20, 1500];
nVars = 4;

%% === Step 4: Define Fitness Function Wrapper ===
% Passing all machine constants and options
fitnessFcn = @(x) fitness_machine_emulation_pso(x, net, target_settings, input_settings, ...
             cap_options, vol_options, mat_const, dia_const, thick_const);

%% === Step 5: PSO Options ===
options = optimoptions('particleswarm', ...
    'SwarmSize', 80, ...
    'MaxIterations', 150, ...
    'Display', 'iter', ...
    'PlotFcn', @pswplotbestf);

rng(1); % For reproducibility

%% === Step 6: Run Particle Swarm Optimization ===
[best_x, best_fitness] = particleswarm(fitnessFcn, nVars, lb_pso, ub_pso, options);

%% === Step 7: Post-Processing & Display ===
% Use round() to get the discrete index from the PSO continuous search
final_cap = cap_options(round(best_x(1)));
final_vol = vol_options(round(best_x(2)));
final_feed = best_x(3);
final_rpm = best_x(4);

% Predict Outputs for Display
input_actual = [mat_const, final_cap, final_vol, final_feed, final_rpm, dia_const, thick_const];
input_transformed = input_actual;
input_transformed(2) = log(input_actual(2)); % Log for Capacitance

input_norm = mapminmax('apply', input_transformed', input_settings);
pred_norm = net(input_norm);
pred_scaled = mapminmax('reverse', pred_norm, target_settings);

MT_final = exp(pred_scaled(1)); % Reverse Log for MT
OC_final = pred_scaled(2);
TA_final = pred_scaled(3);

fprintf("\n=============== PSO MACHINE EMULATED INPUTS ===============\n");
fprintf("Material: %d\n", mat_const);
fprintf("Capacitance: %d nF\n", final_cap);
fprintf("Voltage: %d V\n", final_vol);
fprintf("Feed Rate: %.4f mm/s\n", final_feed);
fprintf("Tool RPM: %.4f\n", final_rpm);
fprintf("\n================== PSO PREDICTED OUTPUTS ==================\n");
fprintf("Machining Time: %.4f s\n", MT_final);
fprintf("Overcut: %.4f um\n", OC_final);
fprintf("Taper Angle: %.4f deg\n", TA_final);

%% ================================================================
%           BALANCED FITNESS FUNCTION (LOG-AWARE)
% ================================================================

function f = fitness_machine_emulation_pso(x, net, target_settings, input_settings, cap_opts, vol_opts, mat, dia, thick)
    % 1. Map continuous PSO position to discrete index
    cap_idx = round(x(1));
    vol_idx = round(x(2));
    
    % Clamp indices to stay within range [1, 3]
    cap_idx = max(1, min(3, cap_idx));
    vol_idx = max(1, min(3, vol_idx));
    
    actual_cap = cap_opts(cap_idx);
    actual_vol = vol_opts(vol_idx);
    actual_feed = x(3);
    actual_rpm = x(4);
    
    % 2. Full input vector + Log Transform on Cap
    input_vec = [mat, actual_cap, actual_vol, actual_feed, actual_rpm, dia, thick];
    input_trans = input_vec;
    input_trans(2) = log(input_vec(2));
    
    % 3. Normalize & Predict
    input_norm = mapminmax('apply', input_trans', input_settings);
    y_pred_norm = net(input_norm);
    y_pred_scaled = mapminmax('reverse', y_pred_norm, target_settings);
    
    % 4. Post-prediction transforms
    MT = exp(y_pred_scaled(1)); 
    OC = y_pred_scaled(2);
    TA = y_pred_scaled(3);
    
    % 5. References & New Weights (w_MT = 0.5)
    MT_ref = 928.33; OC_ref = 7.49; TA_ref = 0.48;       
    w_MT = 0.50; w_OC = 0.25; w_TA = 0.25;  
    
    % 6. Calculate Fitness
    f = (w_MT * (MT/MT_ref)) + (w_OC * (OC/OC_ref)) + (w_TA * (TA/TA_ref));
    
    % Penalty for impossible values
    if TA < 0 || OC < 0 || MT <= 0
        f = 999;
    end
end