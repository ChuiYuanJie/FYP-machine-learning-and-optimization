%% === Step 1: Load Best ANN Model ===
load('loop_ann_fitnet_model_xtwr6.mat');   
net = best_model.net;
input_settings  = best_model.input_settings;
target_settings = best_model.target_settings;

%% === Step 2: Define Discrete Options & Constants ===
cap_options = [1, 10, 100];    % nF
vol_options = [80, 90, 100];   % V

mat_const = 4;        % Example: Case 4 - Stainless Steel
dia_const = 300;      
thick_const = 600;    

%% === Step 3: TLBO Parameters ===
nVars = 4; % [Cap_Idx, Vol_Idx, FeedRate, RPM]
lb = [0.5, 0.5, 2, 200];
ub = [3.5, 3.5, 20, 1500];
popSize = 80;
maxGen = 150;

% Initialize Population
pop = repmat(lb, popSize, 1) + rand(popSize, nVars) .* repmat((ub - lb), popSize, 1);
fitness = zeros(popSize, 1);

% Initial Evaluation
for i = 1:popSize
    fitness(i) = fitness_machine_emulation_tlbo(pop(i,:), net, target_settings, ...
                 input_settings, cap_options, vol_options, mat_const, dia_const, thick_const);
end

%% === Step 4: TLBO Main Loop (with Early Exit) ===
fprintf('TLBO Optimization Progress:\n');
best_fitness_history = zeros(maxGen, 1);

% --- Early Exit Parameters ---
stallGenLimit = 20; % Stops if no improvement for 20 generations
tolFun = 1e-6;      
stallCounter = 0;

for gen = 1:maxGen
    % Get current best for this generation
    [current_best_fit, ~] = min(fitness);
    
    % Check for convergence (Stall Detection)
    if gen > 1
        if abs(current_best_fit - best_fitness_history(gen-1)) < tolFun
            stallCounter = stallCounter + 1;
        else
            stallCounter = 0; % Reset counter if we found a better solution
        end
    end
    
    % Break loop if stagnant
    if stallCounter >= stallGenLimit
        fprintf('TLBO Terminated: Convergence reached at Iteration %d.\n', gen);
        best_fitness_history(gen:maxGen) = current_best_fit; % Fill remaining for plotting
        break;
    end

    for i = 1:popSize
        %% --- TEACHER PHASE ---
        mean_pop = mean(pop);
        [~, teacher_idx] = min(fitness);
        teacher = pop(teacher_idx, :);
        
        TF = round(1 + rand); 
        new_sol = pop(i, :) + rand(1, nVars) .* (teacher - TF * mean_pop);
        
        new_sol = max(min(new_sol, ub), lb);
        new_fit = fitness_machine_emulation_tlbo(new_sol, net, target_settings, ...
                  input_settings, cap_options, vol_options, mat_const, dia_const, thick_const);
        
        if new_fit < fitness(i)
            pop(i, :) = new_sol;
            fitness(i) = new_fit;
        end
        
        %% --- LEARNER PHASE ---
        partner_idx = i;
        while partner_idx == i
            partner_idx = randi(popSize);
        end
        
        if fitness(i) < fitness(partner_idx)
            new_sol = pop(i, :) + rand(1, nVars) .* (pop(i, :) - pop(partner_idx, :));
        else
            new_sol = pop(i, :) + rand(1, nVars) .* (pop(partner_idx, :) - pop(i, :));
        end
        
        new_sol = max(min(new_sol, ub), lb);
        new_fit = fitness_machine_emulation_tlbo(new_sol, net, target_settings, ...
                  input_settings, cap_options, vol_options, mat_const, dia_const, thick_const);
        
        if new_fit < fitness(i)
            pop(i, :) = new_sol;
            fitness(i) = new_fit;
        end
    end
    
    best_fitness_history(gen) = min(fitness);
    if mod(gen, 10) == 0
        fprintf('Iteration %d: Best Fitness = %.6f\n', gen, best_fitness_history(gen));
    end
end
%% === Step 5: Post-Processing ===
[min_fit, best_idx] = min(fitness);
best_x = pop(best_idx, :);

final_cap = cap_options(round(max(1, min(3, best_x(1)))));
final_vol = vol_options(round(max(1, min(3, best_x(2)))));
final_feed = best_x(3);
final_rpm = best_x(4);

% Final Prediction
input_actual = [mat_const, final_cap, final_vol, final_feed, final_rpm, dia_const, thick_const];
input_transformed = input_actual;
input_transformed(2) = log(input_actual(2));
input_norm = mapminmax('apply', input_transformed', input_settings);
pred_norm = net(input_norm);
pred_scaled = mapminmax('reverse', pred_norm, target_settings);

fprintf("\n=============== TLBO MACHINE EMULATED INPUTS ===============\n");
fprintf("Capacitance: %d nF | Voltage: %d V | Feed: %.4f | RPM: %.4f\n", ...
        final_cap, final_vol, final_feed, final_rpm);
fprintf("\n================== TLBO PREDICTED OUTPUTS ==================\n");
fprintf("MT: %.4f s | OC: %.4f um | TA: %.4f deg\n", ...
        exp(pred_scaled(1)), pred_scaled(2), pred_scaled(3));

% Plot Convergence
figure; plot(best_fitness_history, 'LineWidth', 2);
xlabel('Generation'); ylabel('Best Fitness'); title('TLBO Convergence');

%% ================================================================
%           BALANCED FITNESS FUNCTION (LOG-AWARE)
% ================================================================

function f = fitness_machine_emulation_tlbo(x, net, target_settings, input_settings, cap_opts, vol_opts, mat, dia, thick)
    % Rounding to stay on machine settings
    c_idx = max(1, min(3, round(x(1))));
    v_idx = max(1, min(3, round(x(2))));
    
    actual_cap = cap_opts(c_idx);
    actual_vol = vol_opts(v_idx);
    
    input_vec = [mat, actual_cap, actual_vol, x(3), x(4), dia, thick];
    input_trans = input_vec;
    input_trans(2) = log(input_vec(2));
    
    input_norm = mapminmax('apply', input_trans', input_settings);
    y_pred_norm = net(input_norm);
    y_pred_scaled = mapminmax('reverse', y_pred_norm, target_settings);
    
    MT = exp(y_pred_scaled(1)); 
    OC = y_pred_scaled(2);
    TA = y_pred_scaled(3);
    
    % Weights from your specific focus (w_MT = 0.5)
    w_MT = 0.50; w_OC = 0.25; w_TA = 0.25;
    MT_ref = 928.33; OC_ref = 7.49; TA_ref = 0.48;       
    
    f = (w_MT * (MT/MT_ref)) + (w_OC * (OC/OC_ref)) + (w_TA * (TA/TA_ref));
    
    if TA < 0 || OC < 0 || MT <= 0, f = 999; end
end