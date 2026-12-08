import pandas as pd
import networkx as nx
import re
import matplotlib.pyplot as plt
import numpy as np
import random
from numpy.random import Generator, PCG64

# Project - ecosystem modelling using coupled poisson processes.
# https://en.wikipedia.org/wiki/Food_chain#/media/File:Chesapeake_Waterbird_Food_Web.jpg
# Let's go with Ospreys (in ocean city maybe)

# https://conservewildlifenj.org/wp-content/uploads/2026/05/2025-NJ-Osprey-Project-Report.pdf
# 52 ospreys in 2025. Run with that population.
# Arrival time - April

# https://birdsoftheworld.org/bow/species/osprey/cur/introduction


# Biomass modelling for fish / ocean health?
#   - function of temperature
#   - function of ocean PH? (human / environmentally influenced)
# O
# Biomass of fish reduced by human fishing at a constant rate
# Non-homogenous poisson process for osprey feeding - related 

random.seed(100)

class eco_sim_basic():
    def __init__(self, osprey_pairs: int, run_time: int, nruns: int, master_seed: int, food_availability: float):

        self.t = 0
        self.run_time = run_time
        self.nruns = nruns
        self.master_seed = master_seed
        self.run_append = 0
        
        # count of osprey pairs
        self.osprey_pairs = osprey_pairs
        self.eco_graph = nx.Graph()
        self.data_out = pd.DataFrame()

        # food availability  file:///C:/Villanova/year_2/semester_1/stoch_modeling/Project/Papers/fmars-10-1284462.pdf
        self.food_availability = food_availability

        # egg laying rate
        self.eggless_pairs = []
        self.lam_lay = 1 # to be updated using function defined below
        self.tau = None
       
        # Survival probabilities at different rungs of the pecking order
        
        # chick survival proportion - "C:\Villanova\year_2\semester_1\stoch_modeling\Project\Papers\fmars-10-1284462.pdf" 
        # use this?
        self.survival_prop = [0, 0, 0, 0]
        
        self.eggs = []
        self.hatched = {1: [], 2: [], 3: [], 4: []} # up to four egg slots, lowest in the pecking order a chick can be is fourth
        self.failed = []
        self.fledged = []
        self.deceased = [] # deceased includes unhatched eggs, deceased fledglings

        self.eggs_laid = 0
        self.eggs_hatched = 0
        self.eggs_failed = 0
        self.chicks_dead = 0
        self.chicks_fledged = 0

        self.first_lay_time = 0
        self.first_hatch_time = 0
        self.first_fledge_time = 0

    # Setter to restore start condtions for subsequent runs
    def condition_reset(self):
        self.t = 0
        self.eco_graph = nx.Graph()
        self.data_out = pd.DataFrame()

        self.eggless_pairs = []
        self.lam_lay = 1 
        self.tau = None

        self.survival_prop = [0, 0, 0, 0]
        self.eggs = []
        self.hatched = {1: [], 2: [], 3: [], 4: []}
        self.failed = []
        self.fledged = []
        self.deceased = []

        self.eggs_laid = 0
        self.eggs_hatched = 0
        self.eggs_failed = 0
        self.chicks_dead = 0
        self.chicks_fledged = 0

        self.first_lay_time = 0
        self.first_hatch_time = 0
        self.first_fledge_time = 0

    # Define the network - isolated family units of a breeding pair and up to 4
    # chicks. Will start as a parent node with four "empty" child rearing slots. Relevant connections
    # defined.
    def graph_setup(self):
        parent_node = 'Parent'
        child_nodes = ['Chick_1', 'Chick_2', 'Chick_3', 'Chick_4']

        for pair in range(1, self.osprey_pairs+1):
            for node in child_nodes:
                self.eco_graph.add_edge(f'{parent_node}_{pair}', f'{node}_{pair}')
                self.eco_graph.nodes[f'{node}_{pair}']['status'] = 'empty'
                self.eco_graph.nodes[f'{node}_{pair}']['birth_order'] = 0 
                self.eco_graph.nodes[f'{node}_{pair}']['current_order'] = 0 

    # Determine the rate at which breeding pairs lay eggs
    def lay_rate_set(self):
        self.eggless_pairs = []
        self.lam_lay = 0
        for node in self.eco_graph.nodes:
            if re.match('Parent.*', node):
                child_1 = list(self.eco_graph.neighbors(node))[0]
                if self.eco_graph.nodes[child_1]['status'] == 'empty':
                    self.eggless_pairs.append(node)

        # On average, 3-20 days after courtship / nesting begins eggs will be laid
        self.lam_lay = len(self.eggless_pairs) * 0.1


    # Remove a sibling from the hierarchy and update the pecking order (needed for when a chick fledges or dies)
    def reorder_siblings(self, chick: str, new_status: str):
        if new_status == 'dead':
            self.eco_graph.nodes[chick]['status'] = 'dead'
            self.deceased.append(chick)
            self.chicks_dead += 1

        elif new_status == 'fledged':
            self.eco_graph.nodes[chick]['status'] = 'fledged'
            self.fledged.append(chick)
            self.chicks_fledged += 1

        # When a sibling leaves the unit, the siblings below them in the pecking order should
        # move up
        chick_rank = self.eco_graph.nodes[chick]['current_order']
        self.eco_graph.nodes[chick]['current_order'] = 0
        self.hatched[chick_rank].remove(chick)

        # The ranking of the chick's live, younger siblings will all move up by one
        possible_siblings = nx.single_source_shortest_path_length(self.eco_graph, chick, cutoff=2)
        live_younger_siblings = [node for node, dist in possible_siblings.items() 
                                    if dist == 2 and 
                                    self.eco_graph.nodes[node]['status'] == 'chick' and 
                                    self.eco_graph.nodes[node]['current_order'] > chick_rank]

        for sibling in live_younger_siblings:
            prev_order = self.eco_graph.nodes[sibling]['current_order']
            self.hatched[prev_order].remove(sibling)
            self.hatched[prev_order-1].append(sibling)
            self.eco_graph.nodes[sibling]['current_order'] = prev_order - 1

    def survival_prob_setter(self):
        # file:///C:/Villanova/year_2/semester_1/stoch_modeling/Project/Papers/fmars-10-1284462.pdf
        # Availability of food is a predictor of how many of the osprey chicks will survive to fledge.
        # If availability == 5, 2.0 out of 2.7 chicks survive (on average) 
        if self.food_availability >= 5:
            self.survival_prop = [0.98, 0.9, 0.6, 0.3]

        elif self.food_availability < 5 and self.food_availability >= 4:
            self.survival_prop = [0.8, 0.8, 0.5, 0.1]

        elif self.food_availability < 4 and self.food_availability >= 3:
            self.survival_prop = [0.8, 0.6, 0.3, 0.1]

        elif self.food_availability < 3 and self.food_availability >= 2:
            self.survival_prop = [0.75, 0.4, 0.2, 0.1]

        elif self.food_availability < 2 and self.food_availability >= 1:
            self.survival_prop = [0.7, 0.3, 0.1, 0.1]

        elif self.food_availability < 1 and self.food_availability >= 0.5:
            self.survival_prop = [0.5, 0.1, 0.01, 0.01]
        
    def waiting_time(self, run: int):    
        if self.lam_lay != 0:
            self.lay_rate_set()

        lam = sum([vars(self)[key] for key in vars(self).keys() if re.match('.*lam.*', key)])

        if lam == 0:
            return 'nothing', self.run_time - self.t

        rng = np.random.default_rng(seed=self.master_seed)
        tau = rng.exponential(scale=1.0 / lam)

        probs = [vars(self)[key]/lam for key in vars(self).keys() if re.match('.*lam.*', key)]
        events  = [key for key in vars(self).keys() if re.match('.*lam.*', key)]
        selected_event = re.sub(r'lam\_', '', random.choices(events, weights=probs, k=1)[0])
        
        return selected_event, self.t+tau

    def execute_step(self, run: int):

        if self.tau == None and len(self.eggless_pairs) != 0:
            event, self.tau = self.waiting_time(run)

        # egg laying event - select a random pair from our population of breeding pairs with no 
        # eggs. they will lay between 1 and 4 eggs
        if len(self.eggless_pairs) != 0:
            if self.tau <= self.t:
                if self.eggs_laid == 0:
                    self.first_lay_time = self.t

                pair = random.choice(self.eggless_pairs)
                number_of_eggs = random.choices([1,2,3,4], weights=[0.025, 0.025,0.8,0.05], k=1)[0]
                chicks = list(self.eco_graph.neighbors(pair))
                self.tau = None

                for i in range(1, 5):
                    if i <= number_of_eggs:
                        self.eco_graph.nodes[chicks[i-1]]['status'] = 'egg'
                        self.eco_graph.nodes[chicks[i-1]]['hatch_time'] = self.t + random.gauss(35, 2)
                        self.eco_graph.nodes[chicks[i-1]]['fledge_time'] = self.eco_graph.nodes[chicks[i-1]]['hatch_time'] + random.gauss(55, 5)

                        self.eggs_laid += 1
                        self.eggs.append(chicks[i-1])
                    else:
                        self.eco_graph.nodes[chicks[i-1]]['status'] = 'not-taken'

                self.eggs_laid += 1

        for egg in self.eggs:
            if self.eco_graph.nodes[egg]['hatch_time'] <= self.t:
                sucessful_hatch = random.choices(['y', 'n'], [0.8, 0.2], k=1)[0]
                if sucessful_hatch == 'y':

                    if self.eggs_hatched == 0:
                        self.first_hatch_time = self.eco_graph.nodes[egg]['hatch_time']

                    self.eco_graph.nodes[egg]['status'] = 'chick'
                    possible_siblings = nx.single_source_shortest_path_length(self.eco_graph, egg, cutoff=2)
                    # Birth order (number of chicks that have been born before this one, including dead siblings)
                    # Current order - where the chick sits in the hierarchy of it's surviving siblings
                    live_siblings = len([node for node, dist in possible_siblings.items() if dist == 2 and self.eco_graph.nodes[node]['status'] == 'chick'])
                    dead_siblings = len([node for node, dist in possible_siblings.items() if dist == 2 and self.eco_graph.nodes[node]['status'] == 'dead'])
                    
                    self.eco_graph.nodes[egg]['birth_order'] = live_siblings + dead_siblings + 1
                    self.eco_graph.nodes[egg]['current_order'] = live_siblings + 1

                    self.hatched[live_siblings + 1].append(egg) 
                    self.eggs_hatched += 1

                else:
                    self.eco_graph.nodes[egg]['status'] = 'failed hatch'

                self.eggs.remove(egg)

        all_chicks = [item for sublist in [self.hatched[i] for i in self.hatched.keys()] for item in sublist]
        for chick in all_chicks:
            if self.eco_graph.nodes[chick]['fledge_time'] <= self.t:

                if self.chicks_fledged == 0:
                    self.first_fledge_time = self.eco_graph.nodes[chick]['fledge_time']
                
                self.reorder_siblings(chick, 'fledged')

            else:
                # Probability of death is based off of the chick's current position in the hierarchy, and the number of days until it will fledge
                nest_duration = self.eco_graph.nodes[chick]['fledge_time'] - self.eco_graph.nodes[chick]['hatch_time']

                # Enforce a cumulative survival probability based on the average survival probability for it's sibling order, ^1/2*nest_duration
                # to split down into half daily steps
                p_step =self.survival_prop[self.eco_graph.nodes[chick]['current_order']-1]**(1/(2*nest_duration))
                survival = random.choices(['y', 'n'], weights=[p_step, 1-p_step], k=1)[0]

                if survival == 'n':
                    #print(p_step, survival)
                    self.reorder_siblings(chick, 'dead')
        
        snapshot = pd.DataFrame([{'time': self.t, 
                                  'eggs': len(self.eggs),
                                  'failed': len(self.failed),
                                  'hatched': sum([len(hatched) for hatched in self.hatched.values()]),
                                  'died': len(self.deceased),
                                  'fledged': len(self.fledged)}])

        # Snapshot is the state of the system at a given point in time - perhaps not the most useful summary info:
        
        self.data_out = pd.concat([self.data_out, snapshot]).reset_index(drop=True)
        self.t = self.t + 0.5

        #print(snapshot)

    def runner(self, run: int):

        self.graph_setup()
        self.survival_prob_setter()
        self.lay_rate_set()

        while self.t < self.run_time:
            self.execute_step(run)
        
        run_results = pd.DataFrame([{'run': run, 'eggless': len(self.eggless_pairs), 'total_eggs': self.eggs_laid, 'total_hatches': self.eggs_hatched, 'total_failed_eggs': self.eggs_failed, 'total_chicks_dead': self.chicks_dead, 'total_chicks_fledged': self.chicks_fledged, 'chicks': sum([len(hatched) for hatched in self.hatched.values()]), 'eggs': len(self.eggs)}])
        firsts = pd.DataFrame([{'first_lay': self.first_lay_time,  'first_hatch': self.first_hatch_time, 'first_fledge': self.first_fledge_time}])
        
        #print(firsts)
        return run_results, firsts
    
    def multi_run(self):    
        multi_run_results = pd.DataFrame()
        time_snapshots = pd.DataFrame()
        for i in range(0, self.nruns):
            print(i)
            self.run_append += 1
            run_results = self.runner(i)[0].tail(1)
            snapshot = self.runner(i)[1]

            multi_run_results = pd.concat([multi_run_results, run_results]).reset_index(drop=True)
            time_snapshots = pd.concat([time_snapshots, snapshot]).reset_index(drop=True)

            self.condition_reset()
        print(multi_run_results)
        print(time_snapshots)
        return multi_run_results, time_snapshots

    def multi_run_feed(self, food_values: list):
        output_full = pd.DataFrame()
        time_outputs = pd.DataFrame()
        for food_value in food_values:
            print(food_value)
            self.food_availability = food_value
            results_curr = self.multi_run()[0]
            results_curr['checks_per_pair'] = (results_curr['chicks'] + results_curr['total_chicks_fledged'])/self.osprey_pairs
            output_curr = pd.DataFrame([{'food_val': food_value,'chicks_pp': results_curr['checks_per_pair'].mean(), 'chicks_pp_var': results_curr['checks_per_pair'].var(), 'chicks_pp_se': results_curr['checks_per_pair'].var()**0.5/self.nruns**0.5}])
            output_full = pd.concat([output_full, output_curr]).reset_index(drop=True)

            time_values = self.multi_run()[1]
            time_curr = pd.DataFrame([{'food_val': food_value, 'first_hatch': time_values['first_hatch'].mean(), 'first_fledge':time_values['first_fledge'].mean(), 'first_fledge_var': time_values['first_fledge'].var(), 'first_fledge_se': time_values['first_fledge'].var()**0.5 / self.nruns**0.5}])
            time_outputs = pd.concat([time_outputs, time_curr])

        output_full.to_excel('rework_model_results.xlsx')
        print(output_full)
        print(time_outputs)

def main():
    sim = eco_sim_basic(20, 300, 100, 1234, 2.5)
    sim.multi_run_feed([5.5,4.5,3.5,2.5,1.5,0.5])

if __name__ == '__main__':
    main()