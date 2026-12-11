import csv
from mpi4py import MPI
import warnings
import numpy as np
import os
from prettytable import PrettyTable
import sys
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import matplotlib as mpl
from esr.fitting.sympy_symbols import *
from esr.esd import ExcessSurfaceDensity
from esr.generation import simplifier
from esr.fitting.WL_likelihood import WLLikelihood
import sympy
import pickle
import pandas as pd

from itertools import combinations

warnings.filterwarnings("ignore")

comm = MPI.COMM_WORLD
rank = comm.Get_rank()
size = comm.Get_size()

import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl
from matplotlib import cm

def plot_combined(name, fcn_list, params, DL, dirname, xscale='log', yscale='log', NFW=False):
    print('\nMaking plots', flush=True)

    import matplotlib as mpl

    # Set global font sizes
    mpl.rcParams['axes.labelsize'] = 16  # Font size for axis labels
    mpl.rcParams['xtick.labelsize'] = 12  # Font size for x-axis tick labels
    mpl.rcParams['ytick.labelsize'] = 12  # Font size for y-axis tick labels
    mpl.rcParams['legend.fontsize'] = 12  # Font size for the legend
    mpl.rcParams['font.size'] = 14  # General font size

    vmin = 1e-2
    vmax = 1
    tmax = 5

    NFW= True

    # likelihood and data
    data_file = 'XXL/' + str(name) + '.txt'
    run_name = 'WL_' + str(name)
    likelihood = WLLikelihood(data_file, run_name, data_dir=None, fn_set='core_maths')

    # if NFW:
    fcn_NFW = ['a0 / (x * (a1 + x)**2)']
    params_NFW = np.array([[45.42799462, 0.36449588, 0, 0]])
    DL_NFW = 33.90233990017775

    fcn_list = fcn_NFW + fcn_list
    params = np.concatenate((params_NFW, params), axis=0)
    DL = np.hstack((DL_NFW, DL))

    DL_min = np.amin(DL[np.isfinite(DL)])
    alpha = DL_min - DL
    alpha = np.exp(alpha)

    # Create subplots
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    number_fun = 4
    vmin = np.min(alpha[:number_fun])*10**-1
    print(alpha[:number_fun])
    print(vmin)

    # cmap = cm.hot_r
    cmap= cm.seismic
    norm = mpl.colors.LogNorm(vmin=vmin, vmax=vmax)
    #not log
    # norm = mpl.colors.Normalize(vmin=0,vmax=1)

    for i in range(min(len(fcn_list), 4)):
        fcn_i = fcn_list[i].replace('\'', '')
        max_param = 4
        
        k = simplifier.count_params([fcn_i], max_param)[0]
        measured = params[i, :k]

        print('%i of %i:' % (i + 1, len(fcn_list)), fcn_i, DL[i], alpha[i], measured)

        fcn_i, eq = likelihood.run_sympify(fcn_i, tmax=tmax)

        if k == 0:
            eq_numpy = sympy.lambdify([x], eq, modules=["numpy"])
        elif k > 1:
            all_a = ' '.join([f'a{i}' for i in range(k)])
            all_a = list(sympy.symbols(all_a, real=True))
            eq_numpy = sympy.lambdify([x] + all_a, eq, modules=["numpy"])
        else:
            eq_numpy = sympy.lambdify([x, a0], eq, modules=["numpy"])

        x_array = np.linspace(np.min(likelihood.xvar), likelihood.xvar.max(), 1000)

        esd = ExcessSurfaceDensity.calculate(x_array, eq_numpy, params=measured)
        ypred = eq_numpy(x_array, *measured)

        # Plot the ESD on the first subplot
        if NFW and i == 0:
            ax1.plot(x_array, esd, color='red', zorder=len(fcn_list)-i, label='NFW')
        else:
            ax1.plot(x_array, esd, color='k', zorder=len(fcn_list)-i)

        # Plot density on the second subplot
        if NFW and i == 0:
            ax2.plot(x_array, ypred, color='red', zorder=len(fcn_list)-i)
        elif i == 3:
            ax2.plot(x_array, ypred + 100, color='k', zorder=len(fcn_list)-i)
        else:
            ax2.plot(x_array, ypred, color='k', zorder=len(fcn_list)-i)

    # Adding likelihood data points to ax1 (ESD plot)
    if hasattr(likelihood, 'yerr'):
        ax1.errorbar(likelihood.xvar, likelihood.yvar, yerr=likelihood.yerr, fmt='.', markersize=5, zorder=len(fcn_list)+1, capsize=1, elinewidth=1, color='black', alpha=1)
    else:
        ax1.plot(likelihood.xvar, likelihood.yvar, '.', color='k', ms=5, zorder=len(fcn_list)+1, alpha=1)

    # Set scales and labels
    ax1.set_xscale(xscale)
    ax1.set_yscale(yscale)
    ax1.set_xlabel(r'$R (Mpc)$')
    ax1.set_ylabel(r'$ESD (10^{12} M_{\odot}/Mpc^2)$')
    ax1.set_ylim(likelihood.yvar.min() * 0.9, likelihood.yvar.max() * 1.1)
    ax1.legend(loc='upper right')

    ax2.set_xscale(xscale)
    ax2.set_yscale(yscale)
    ax2.set_xlabel(r'$r (Mpc)$')
    ax2.set_ylabel(r'$\rho (10^{12} M_{sun}/Mpc^3)$')
    # ax2.legend(loc='upper right')

    # Create a shared colorbar
    plt.show()
    # Save the figure
    fig.savefig(dirname + '/combined_plot_' + str(name) + '.png', dpi=300)
    print(dirname + '/combined_plot_' + str(name) + '.png')

    plt.close(fig)



def plot(name, fcn_list, params, DL, dirname, xscale='log', yscale='log', NFW=True):
    print('\nMaking plots', flush=True)

    import matplotlib as mpl

    # Set global font sizes
    mpl.rcParams['axes.labelsize'] = 12  # Font size for axis labels
    mpl.rcParams['xtick.labelsize'] = 11  # Font size for x-axis tick labels
    mpl.rcParams['ytick.labelsize'] = 11  # Font size for y-axis tick labels
    # mpl.rcParams['legend.fontsize'] = 12  # Font size for the legend
    mpl.rcParams['font.size'] = 12  # General font size

    vmin = 1e-3
    vmax = 1
    tmax = 5

    #likelihood and data
    data_file = 'XXL/' + str(name) + '.txt'
    run_name = 'WL_' + str(name)
    likelihood = WLLikelihood(data_file, run_name, data_dir=None, fn_set = 'core_maths')  

    NFW=True

    if NFW:
        # fcn_NFW = ['a0 / (x * (a1 + x)**2)']
        # params_NFW = np.array([[70.18463205, 0.79648191, 0, 0]])
        # DL_NFW = 123.3880824099034

        #91
        fcn_NFW = ['a0 / (x * (a1 + x)**2)']
        params_NFW = np.array([[45.42799462, 0.36449588, 0, 0]])
        DL_NFW = 33.90233990017775

        fcn_list = fcn_NFW + fcn_list
        params = np.concatenate((params_NFW, params), axis=0)
        DL = np.hstack((DL_NFW, DL))

    DL_min = np.amin(DL[np.isfinite(DL)])
    alpha = DL_min - DL
    alpha = np.exp(alpha)


    fig  = plt.figure(figsize=(7,5))
    ax1  = fig.add_axes([0.10,0.10,0.70,0.85])
    cmap = cm.hot_r
    #not log
    # norm = mpl.colors.Normalize(vmin=vmin,vmax=vmax)

    number_fun = 4
    vmin = np.min(alpha[:number_fun])*10**-1
    norm = mpl.colors.LogNorm(vmin=vmin,vmax=vmax)

    fig2 = plt.figure(figsize=(7,5))
    axfig2  = fig2.add_axes([0.10,0.10,0.70,0.85])


    for i in range(min(len(fcn_list),5)):

        fcn_i = fcn_list[i].replace('\'', '')
        max_param = 4
        
        k = simplifier.count_params([fcn_i], max_param)[0]
        measured = params[i,:k]

        print('%i of %i:'%(i+1,len(fcn_list)), fcn_i, DL[i], alpha[i])
        
        # try:
        fcn_i, eq= likelihood.run_sympify(fcn_i, tmax=tmax)
        
        if k == 0:
            eq_numpy = sympy.lambdify([x], eq, modules=["numpy"])
        elif k > 1:
            all_a = ' '.join([f'a{i}' for i in range(k)])
            all_a = list(sympy.symbols(all_a, real=True))
            eq_numpy = sympy.lambdify([x] + all_a, eq, modules=["numpy"])
        else:
            eq_numpy = sympy.lambdify([x, a0], eq, modules=["numpy"])

        #Plot the ESD on the first figure        
        # x_array = np.linspace(0, likelihood.xvar.max(), 1000)
        x_array = np.linspace(np.min(likelihood.xvar), likelihood.xvar.max(), 1000)

        esd = ExcessSurfaceDensity.calculate(x_array, eq_numpy, params=measured)
        ypred = eq_numpy(x_array, *measured)

        # if NFW and i == 0:
        #     ax1.plot(x_array, esd, color='blue', zorder=len(fcn_list)-i, label='NFW')
        # else:
        if np.isscalar(esd):
            ax1.plot(x_array, [esd]*len(likelihood.xvar), color=cmap(norm(alpha[i])), zorder=len(fcn_list)-i)
        else:
            ax1.plot(x_array, esd, color=cmap(norm(alpha[i])), zorder=len(fcn_list)-i)


        #plot density
        if NFW and i == 0:
            axfig2.plot(x_array, ypred, color='blue', zorder=len(fcn_list)-i, label='NFW')
        else:
            if np.isscalar(ypred):
                axfig2.plot(x_array, [ypred]*len(x_array), color=cmap(norm(alpha[i])), zorder=len(fcn_list)-i)
            else:
                axfig2.plot(x_array, ypred, color=cmap(norm(alpha[i])), zorder=len(fcn_list)-i)
        
    if hasattr(likelihood, 'yerr'):
        ax1.errorbar(likelihood.xvar, likelihood.yvar, yerr=likelihood.yerr, fmt='.', markersize=5, zorder=len(fcn_list)+1, capsize=1, elinewidth=1, color='darkblue', alpha=1)
    else:
        ax1.plot(likelihood.xvar, likelihood.yvar, '.', color='k', ms=5, zorder=len(fcn_list)+1, alpha=1)
    ax1.set_xlabel(r'$r_{proj} (Mpc)$')
    ax1.set_ylabel(r'$ESD (10^{12} M_{\odot}/Mpc^2)$')
    ax1.set_xscale(xscale)
    ax1.set_yscale(yscale)
    if xscale != 'log':
        ax1.set_xlim(0, None)
    ax1.set_ylim(likelihood.yvar.min() * 0.9, likelihood.yvar.max() * 1.1)

    ax2  = fig.add_axes([0.85,0.10,0.05,0.85])
    cb1  = mpl.colorbar.ColorbarBase(ax2,cmap=cmap,norm=norm,orientation='vertical')
    cb1.set_label(r'$\exp \left( MDL - DL \right)$')
    fig.tight_layout()
    # fig.legend(loc='upper right', bbox_to_anchor=(0.8, 0.95))
    fig.savefig(dirname + '/plot_cluster_report' + str(name) + '.png', dpi=300)
    print(dirname + '/plot_cluster_' + str(name) + '.png')
    fig.clf()
    # plt.show()
    plt.close(fig)



    
#     data = []
#     for i, fname in enumerate(all_f):
#         print(i, fname)


        
#         # print(data)
            
    # max_param = len(data[0]) - 7
    # print('max_param', max_param)


    # params = np.array([d[-max_param:(4 - max_param)] for d in data], dtype=float)

    # #find the index of best fucns in combine
    # funcs = []
    # params_funcs = []
    # DL_funcs = []



    #     #save the best funcs to later plot
    #     funcs.append(fun)
    #     params_funcs.append(params[index])
    #     DL_funcs.append(DL[index])

    # #plot the best funcs\
    # plot(name, funcs, params_funcs, DL_funcs, dirname, xscale='log', yscale='log', NFW=True)

# def plot_params():


def get_functions_global_params(fcn_list_sorted, DL_sorted, p0, p1, p2, p3, u1, u2, u3, u4, comp,  BIC = False):
    Delta_DL_local = DL_sorted - DL_sorted[0]

    params = np.array([p0, p1, p2, p3]).T
    uncertainties = np.array([u1, u2, u3, u4]).T 

    print('shape', np.array(params).shape)

    #params shape: (number of clusters, number of functions, 4 params)
    #uncertainties shape: (number of clusters, number of functions, 4 params)

    def calculate_Delta(params, uncertainties, BIC = False, max_combination_size=4):
        if BIC:
            n_global = 1
            n_clusters = 12
            n_points = n_clusters*9
            #BIC criteria
            Delta_nparams = n_global*n_clusters - n_global
            Delta_BIC = Delta_nparams*np.log(n_points) + 2*Delta_DL_local
            
            return Delta_BIC, 0

        else:
            Delta_MDL_values = []
            param_indices_values = []
            N = len(params) #number of clusters
            print('N', N)
            for num_params in range(1, min(max_combination_size, params.shape[2]) + 1):
                for param_indices in combinations(range(params.shape[2]), num_params):
                    global_params = params[:, :, param_indices]
                    global_uncertainties = uncertainties[:, :, param_indices]

                    Fisher_diag = 12./global_uncertainties**2

                    fisher_term = 1/2*np.log(Fisher_diag) + np.log(np.abs(global_params))
                    fisher_term[global_params == 0] = 0
                    fisher_term[global_uncertainties == 0] = 0
                    sum_over_global_params = np.sum(fisher_term, axis=2)
                    # print('Delta_MDL', sum_over_global_params)
                    # sys.exit()

                    #sum over all galaxies
                    # print('sum_over_global_params', np.sum(sum_over_global_params, axis=0))
                    Delta_MDL = np.sum(sum_over_global_params, axis=0) + len(param_indices)*(np.log(2) - N/2*np.log(3))
                    # print(len(param_indices)*(np.log(2) - N/2*np.log(3)))
                    # print(N)
                    # print('Delta_MDL', Delta_MDL)
                    # sys.exit()

                    Delta_MDL_values.append(Delta_MDL)
                    param_indices_values.append(param_indices)
            
            return Delta_MDL_values, param_indices_values
            

    max_Delta_global, indices = calculate_Delta(params, uncertainties) #index_combination, #number of fucntions

    func_to_save = []
    indices_to_save = []
    comps_to_save = []
    diff_to_sort = []
    num = 0
    print(len(fcn_list_sorted))
    for i in range(len(fcn_list_sorted)):
        for index_combination in range(len(max_Delta_global)):
            # print(num, fcn_list_sorted[i], max_Delta_global[index_combination][i], Delta_DL_local[i])
            delta_difference = max_Delta_global[index_combination][i] - Delta_DL_local[i]

            if delta_difference > 0:
            #if max_Delta_global[index_combination][i] > Delta_DL_local[i]:
                num_params = simplifier.count_params([fcn_list_sorted[i]], 4)[0]
                indices_to_print = indices[index_combination]
                #maybe take out funcs with divergences
                if np.any(indices_to_print > (num_params - 1)):
                    continue
                else:
                    num += 1
                    print(num, fcn_list_sorted[i], indices_to_print, max_Delta_global[index_combination][i]- Delta_DL_local[i])

                # return True
                    
                    func_to_save.append(fcn_list_sorted[i])
                    indices_to_save.append(indices_to_print)
                    comps_to_save.append(comp[i])

                    diff_to_sort.append((delta_difference, fcn_list_sorted[i], indices_to_print, comp[i]))
        # if Delta[i] > Delta_DL:
        #     print(fcn_list_sorted[i], Delta[i], DL_sorted[i], params[i], uncertainties[i])
        #     return True
                    
        # Sort the list by the difference in descending order
        diff_to_sort_sorted = sorted(diff_to_sort, key=lambda x: x[0], reverse=True)

        # Save the sorted functions
        with open('esr/fitting/output_decreasing/output/combining_clusters/glolbal_local_funcs.txt', 'w') as f:
            for delta_diff, func, indices, complexity in diff_to_sort_sorted:
                f.write(f'{func}|{str(indices)}|{complexity}\n')
                    

def main(name, dirname, plot= False):
    savename = 'combine_all_comp_' + str(name) + '.txt'
    savename_dat = 'combine_all_comp_' + str(name) + '.dat'

    if rank != 0:
        return

    all_f = os.listdir(dirname)
    all_f = [f for f in all_f if f.startswith('final_')]
    all_f.sort()
    # print(all_f)
    all_comp = [int(f[len('final_'):-len('.dat')]) for f in all_f]

    print(dirname)
    params_f = os.listdir(dirname)
    params_f = [f for f in params_f if f.endswith('.pkl')]
    params_f.sort()
    print(params_f)

    
    data = []
    p0, p1, p2, p3 = np.array([]), np.array([]), np.array([]), np.array([])
    d0, d1, d2, d3 = np.array([]), np.array([]), np.array([]), np.array([])
    for i, fname in enumerate(all_f):
        print(i, fname)

        with open(dirname + '/' +  fname, "r") as f:
            reader = csv.reader(f, delimiter=';')
            data_comp = [row for row in reader]
            # print(len(data_comp))
            # if i == 4:
            #     print(data_comp[4])
            # print(data_comp)
            for row in data_comp:
                row.append(all_comp[i])
            data.extend(data_comp)


        with open(dirname + '/' +  params_f[i], "rb") as f:
            params = pickle.load(f)
            # if i == 4:
            #     print(params['a0'][4])
            p0 = np.concatenate((p0, params['a0'])) if p0.size else params['a0']
            p1 = np.concatenate((p1, params['a1'])) if p1.size else params['a1']
            p2 = np.concatenate((p2, params['a2'])) if p2.size else params['a2']
            p3 = np.concatenate((p3, params['a3'])) if p3.size else params['a3']

            d0 = np.concatenate((d0, params['d0'])) if d0.size else params['d0']
            d1 = np.concatenate((d1, params['d1'])) if d1.size else params['d1']
            d2 = np.concatenate((d2, params['d2'])) if d2.size else params['d2']
            d3 = np.concatenate((d3, params['d3'])) if d3.size else params['d3']

            # uncertainties = pickle.load(f)


    if not data:
        print("No functions with finite DL found, so will not make figure")
        return


    max_param = len(data[0]) - 7
    print('max_param', max_param)

    fcn_list = [d[1] for d in data]
    DL = np.array([float(d[2]) for d in data])
    Prel = np.array([float(d[2]) for d in data])
    negloglike = np.array([float(d[4]) for d in data])
    codelen = np.array([float(d[5]) for d in data])
    ayfeyn = np.array([float(d[6]) for d in data])
    divergence = np.array([d[-2] for d in data])
    comp = np.array([int(d[-1]) for d in data])

    params = np.array([d[-max_param:(4 - max_param)] for d in data], dtype=float)

    if not np.any(np.isfinite(DL)):
        print('Add DL are infinite, so skipping plot')
        return

    # Get indices that would sort DL in ascending order
    sorted_indices = np.argsort(DL)

    # print(len(DL))

    # Apply the sorted indices to all arrays
    fcn_list_sorted = [fcn_list[i] for i in sorted_indices]
    DL_sorted = DL[sorted_indices]
    # Prel_sorted = Prel[sorted_indices]
    negloglike_sorted = negloglike[sorted_indices]
    codelen_sorted = codelen[sorted_indices]
    ayfeyn_sorted = ayfeyn[sorted_indices]
    comp_sorted = comp[sorted_indices]
    params_sorted = params[sorted_indices]

    # print('pp', p0)



    #sorted params and uncertainties
    p0 = p0[sorted_indices]
    p1 = p1[sorted_indices]
    p2 = p2[sorted_indices]
    p3 = p3[sorted_indices]

    d0 = d0[sorted_indices]
    d1 = d1[sorted_indices]
    d2 = d2[sorted_indices]
    d3 = d3[sorted_indices]

    #Calculate Prel
    Prel_DL = DL_sorted - DL_sorted[0]                # Always gives 0 for the 0th function, so this gets the highest Prel

    Prel = np.exp(-Prel_DL)             # Don't want to use every fcn here bc they could be inf or nan, but the best 1000 should be fine
    Prel[~np.isfinite(Prel) | np.isnan(Prel)] = 0.0
    Prel /= np.sum(Prel)  

    # Table by complexity
    headers = ["Rank", "Function", "DL", "Prel", "negloglike", "codelen", "ayfeyn"] + ["Mean a0", "Std a0", "Mean a1", "Std a1", "divergence"] + ["comp"]
    table_data = []

    negloglike_list = []
    duplicate_list = []
    no_duplicates_fcn_list = []  # List of unique functions
    comp_list = []  # List of complexities for unique entries
    DL_list = []  # List of DL values for unique entries
    rank = 0
    for i in range(len(fcn_list_sorted)):
        if DL_sorted[i] == np.inf or np.isnan(DL_sorted[i]):
            continue
        elif negloglike_sorted[i] in negloglike_list:
            # Handle duplicates
            duplicate_list.append(negloglike_sorted[i])
            i_orig = negloglike_list.index(negloglike_sorted[i])  # Index of the original
            print(
                "%s is a duplicate of %s. "
                "The original has complexity=%d, DL=%f, negloglike=%f "
                "while the duplicate has complexity=%d, DL=%f, negloglike=%f"
                % (
                    fcn_list_sorted[i], no_duplicates_fcn_list[i_orig],
                    comp_list[i_orig], DL_list[i_orig], negloglike_list[i_orig],
                    comp_sorted[i], DL_sorted[i], negloglike_sorted[i]
                )
            )
            continue

        else:
            # Process unique entries
            rank += 1
            negloglike_list.append(negloglike_sorted[i])
            no_duplicates_fcn_list.append(fcn_list_sorted[i])  # Register function as unique
            comp_list.append(comp_sorted[i])  # Register complexity
            DL_list.append(DL_sorted[i])  # Register DL value
            row = [
                rank,
                fcn_list_sorted[i],
                f'{DL_sorted[i]:.2f}',  # Use scientific notation for large numbers
                f'{Prel[i]:.2f}',
                f'{negloglike_sorted[i]:.2f}',
                f'{codelen_sorted[i]:.2f}',
                f'{ayfeyn_sorted[i]:.2f}'
            ] + [f'{p:.2e}' for p in params_sorted[i]] + [divergence[i]] + [comp_sorted[i]]
            table_data.append(row)

    pretty_table = PrettyTable()
    pretty_table.field_names = headers

    for row in table_data:
        pretty_table.add_row(row)
    print(pretty_table)

    output_file = dirname + '/' +  savename
    print(f"Saving table to {output_file}")

    #save table_data to a file
    output_file_dat = dirname + '/' +  savename_dat
    df = pd.DataFrame(table_data)

    # Save to a .dat file
    df.to_csv(output_file_dat, sep="\t", index=False)
    print(f"Saving table to {output_file_dat}")

    # with open(output_file, 'w') as f:
    #     f.write(str(pretty_table))

    # name_cluster = '76'
    # plot_best_funs_one_galaxy(name_cluster, fcn_list_sorted)

    if plot:
        plot_combined(name, fcn_list_sorted, params_sorted, DL_sorted, dirname, NFW=True)

    # Save the table to a file
    with open(output_file, "w") as f:
        f.write(pretty_table.get_string())


    #check for which fucntions we need to do global and local
    get_functions_global_params(fcn_list_sorted, DL_sorted, p0, p1, p2, p3, d0, d1, d2, d3, comp_sorted, BIC = False)











