# Paired 200 — Rust vs Blood vs Whizzler

200 standalone compute benchmarks with identical Rust (`main.rs`) and Blood (`src/<name>.blood`) implementations, each in its own folder.

Measured single-threaded on Apple M4 Pro (`rustc 1.101.0 -Copt-level=3`, Blood `0.0.20 --release --opt 3`, the Whizzler working tree (2026-12-31) with zero LLVM fallbacks). Every benchmark produced bit-identical checksums across all three builds.

| Summary (200 benchmarks) | Rust time | Blood time | Whizzler time |
| --- | ---: | ---: | ---: |
| **Total median time** | 68.98 ms | 71.95 ms | **49.56 ms** |
| **Whizzler faster** | **189 / 200** (−28.2%) | **194 / 200** (−31.1%) | — |

## Run them yourself

```sh
python3 bench/paired200 --case mandelbrot --trials 6
python3 bench/paired200 --trials 6
python3 bench/paired200 --verify-only
```

## All 200 benchmarks

| Name | Rust time | Blood time | Whizzler time |
| --- | ---: | ---: | ---: |
| [`mandelbrot`](mandelbrot/) | 528.3 µs | 549.0 µs | **175.4 µs** |
| [`julia`](julia/) | 449.4 µs | 435.9 µs | **175.7 µs** |
| [`burning_ship`](burning_ship/) | 984.9 µs | 993.4 µs | **288.2 µs** |
| [`newton`](newton/) | 351.3 µs | 378.3 µs | **306.5 µs** |
| [`mandelbulb`](mandelbulb/) | 1,722.2 µs | 1,677.3 µs | **1,076.1 µs** |
| [`sierpinski`](sierpinski/) | 20.2 µs | 22.6 µs | **7.2 µs** |
| [`koch_snowflake`](koch_snowflake/) | 122.3 µs | 123.1 µs | **74.7 µs** |
| [`dragon`](dragon/) | 119.9 µs | 125.7 µs | **47.5 µs** |
| [`barnsley_fern`](barnsley_fern/) | 231.9 µs | 237.4 µs | **155.2 µs** |
| [`fractal_tree`](fractal_tree/) | 61.9 µs | 62.0 µs | **42.6 µs** |
| [`boids`](boids/) | 215.4 µs | 194.2 µs | **181.5 µs** |
| [`murmuration`](murmuration/) | 466.6 µs | 463.7 µs | **450.8 µs** |
| [`ant_colony`](ant_colony/) | 869.9 µs | 844.0 µs | **669.8 µs** |
| [`particle_swarm`](particle_swarm/) | 346.1 µs | 339.2 µs | **262.5 µs** |
| [`predator_prey`](predator_prey/) | 133.4 µs | 131.8 µs | **117.2 µs** |
| [`bee_colony`](bee_colony/) | 439.2 µs | 443.9 µs | **323.8 µs** |
| [`firefly`](firefly/) | 1,163.2 µs | 1,149.6 µs | **1,023.6 µs** |
| [`physarum`](physarum/) | 412.1 µs | 439.8 µs | **245.0 µs** |
| [`vicsek`](vicsek/) | 204.6 µs | 190.8 µs | **184.0 µs** |
| [`game_of_life`](game_of_life/) | 876.5 µs | 733.8 µs | **107.0 µs** |
| [`bfs`](bfs/) | 22.3 µs | 23.4 µs | **20.1 µs** |
| [`dfs`](dfs/) | 18.3 µs | 17.6 µs | **14.2 µs** |
| [`dijkstra`](dijkstra/) | 1,153.2 µs | 1,342.3 µs | **960.8 µs** |
| [`astar`](astar/) | 807.1 µs | 909.9 µs | **696.2 µs** |
| [`bidirectional_bfs`](bidirectional_bfs/) | **24.5 µs** | 27.0 µs | 28.1 µs |
| [`bellman_ford`](bellman_ford/) | 42.6 µs | 45.9 µs | **28.8 µs** |
| [`floyd_warshall`](floyd_warshall/) | 174.3 µs | 196.0 µs | **83.0 µs** |
| [`jump_point`](jump_point/) | 557.1 µs | 604.8 µs | **443.9 µs** |
| [`prim`](prim/) | 87.0 µs | 77.5 µs | **35.8 µs** |
| [`kruskal`](kruskal/) | 85.1 µs | 89.2 µs | **45.4 µs** |
| [`n_queens`](n_queens/) | 728.4 µs | 789.7 µs | **0.0 µs** |
| [`sudoku`](sudoku/) | 560.2 µs | 723.0 µs | **459.9 µs** |
| [`hanoi`](hanoi/) | 101.9 µs | 88.9 µs | **86.8 µs** |
| [`knights_tour`](knights_tour/) | 10,332.2 µs | 8,568.7 µs | **8,497.0 µs** |
| [`fibonacci`](fibonacci/) | 79.5 µs | 111.1 µs | **56.3 µs** |
| [`ackermann`](ackermann/) | 439.0 µs | 453.3 µs | **0.0 µs** |
| [`alpha_beta`](alpha_beta/) | 213.9 µs | 250.3 µs | **203.5 µs** |
| [`dancing_links`](dancing_links/) | 423.1 µs | 516.1 µs | **322.1 µs** |
| [`recursive_maze`](recursive_maze/) | 26.8 µs | 28.1 µs | **25.4 µs** |
| [`traveling_salesman`](traveling_salesman/) | 61.1 µs | 64.7 µs | **57.8 µs** |
| [`n_body`](n_body/) | 263.4 µs | 263.1 µs | **206.4 µs** |
| [`barnes_hut`](barnes_hut/) | **1,645.2 µs** | 1,685.9 µs | 1,656.5 µs |
| [`sph`](sph/) | 403.0 µs | 403.5 µs | **275.9 µs** |
| [`verlet_cloth`](verlet_cloth/) | 1,219.4 µs | **1,178.0 µs** | 1,204.1 µs |
| [`lattice_boltzmann`](lattice_boltzmann/) | 277.0 µs | 282.3 µs | **249.3 µs** |
| [`molecular_dynamics`](molecular_dynamics/) | 139.5 µs | **108.1 µs** | 111.3 µs |
| [`falling_sand`](falling_sand/) | 179.6 µs | 182.6 µs | **127.8 µs** |
| [`spring_mass`](spring_mass/) | 44.1 µs | 40.6 µs | **39.5 µs** |
| [`double_pendulum`](double_pendulum/) | 447.2 µs | 466.5 µs | **439.7 µs** |
| [`particle_collision`](particle_collision/) | 222.6 µs | 684.4 µs | **146.1 µs** |
| [`ray_tracing`](ray_tracing/) | 610.2 µs | 580.8 µs | **578.8 µs** |
| [`path_tracing`](path_tracing/) | 1,448.4 µs | **1,429.9 µs** | 1,543.6 µs |
| [`ray_marching`](ray_marching/) | 1,455.2 µs | 1,439.8 µs | **955.1 µs** |
| [`rasterization`](rasterization/) | 247.4 µs | 406.8 µs | **223.6 µs** |
| [`marching_cubes`](marching_cubes/) | 129.3 µs | 130.1 µs | **116.2 µs** |
| [`perlin`](perlin/) | 71.5 µs | 90.2 µs | **34.5 µs** |
| [`simplex`](simplex/) | **129.0 µs** | 165.2 µs | 131.7 µs |
| [`voronoi`](voronoi/) | 813.0 µs | 924.0 µs | **713.8 µs** |
| [`delaunay`](delaunay/) | **169.5 µs** | 246.7 µs | 170.0 µs |
| [`bvh`](bvh/) | 290.2 µs | 310.7 µs | **258.3 µs** |
| [`quicksort`](quicksort/) | 332.7 µs | 329.7 µs | **290.1 µs** |
| [`merge_sort`](merge_sort/) | **426.8 µs** | 428.4 µs | 433.2 µs |
| [`heap_sort`](heap_sort/) | 197.7 µs | 189.7 µs | **186.2 µs** |
| [`radix_sort`](radix_sort/) | 62.7 µs | 64.1 µs | **40.0 µs** |
| [`timsort`](timsort/) | 319.2 µs | 333.9 µs | **225.0 µs** |
| [`bitonic_sort`](bitonic_sort/) | 896.8 µs | 807.2 µs | **421.5 µs** |
| [`shell_sort`](shell_sort/) | 590.0 µs | 583.9 µs | **510.2 µs** |
| [`counting_sort`](counting_sort/) | 137.5 µs | 142.9 µs | **114.3 µs** |
| [`quickselect`](quickselect/) | 74.8 µs | 79.7 µs | **54.4 µs** |
| [`binary_search`](binary_search/) | 74.7 µs | 75.6 µs | **57.9 µs** |
| [`levenshtein`](levenshtein/) | 336.9 µs | 331.5 µs | **238.1 µs** |
| [`lcs`](lcs/) | 198.1 µs | 171.5 µs | **134.9 µs** |
| [`smith_waterman`](smith_waterman/) | 465.7 µs | 471.4 µs | **338.9 µs** |
| [`needleman_wunsch`](needleman_wunsch/) | **310.5 µs** | 330.1 µs | 316.9 µs |
| [`dynamic_time_warping`](dynamic_time_warping/) | 323.4 µs | 324.1 µs | **194.1 µs** |
| [`knapsack`](knapsack/) | 161.5 µs | 260.8 µs | **62.8 µs** |
| [`matrix_chain`](matrix_chain/) | 253.5 µs | 296.0 µs | **188.8 µs** |
| [`kmp`](kmp/) | 362.0 µs | 346.6 µs | **244.5 µs** |
| [`aho_corasick`](aho_corasick/) | 307.6 µs | 336.2 µs | **158.0 µs** |
| [`boyer_moore`](boyer_moore/) | 334.3 µs | 319.0 µs | **179.6 µs** |
| [`gemm`](gemm/) | 146.7 µs | 165.0 µs | **109.3 µs** |
| [`fft`](fft/) | 74.9 µs | 80.3 µs | **57.0 µs** |
| [`dct`](dct/) | 214.5 µs | 220.4 µs | **189.7 µs** |
| [`gaussian_elimination`](gaussian_elimination/) | 141.0 µs | 145.1 µs | **109.0 µs** |
| [`lu`](lu/) | 176.8 µs | 154.8 µs | **114.4 µs** |
| [`cholesky`](cholesky/) | 201.2 µs | 206.1 µs | **131.0 µs** |
| [`jacobi`](jacobi/) | 142.6 µs | 169.1 µs | **132.5 µs** |
| [`gauss_seidel`](gauss_seidel/) | 651.1 µs | 668.0 µs | **444.1 µs** |
| [`monte_carlo_pi`](monte_carlo_pi/) | 1,211.9 µs | 1,721.5 µs | **229.1 µs** |
| [`sieve`](sieve/) | 256.0 µs | 238.1 µs | **151.9 µs** |
| [`gaussian_blur`](gaussian_blur/) | 106.1 µs | 115.2 µs | **64.0 µs** |
| [`sobel`](sobel/) | 98.9 µs | 296.5 µs | **67.0 µs** |
| [`canny`](canny/) | 344.3 µs | 373.0 µs | **285.9 µs** |
| [`median`](median/) | 662.7 µs | 699.2 µs | **155.9 µs** |
| [`flood_fill`](flood_fill/) | 160.5 µs | 188.6 µs | **154.2 µs** |
| [`seam_carving`](seam_carving/) | 641.2 µs | 1,311.8 µs | **562.0 µs** |
| [`gray_scott`](gray_scott/) | 350.9 µs | 350.3 µs | **295.9 µs** |
| [`wave_function_collapse`](wave_function_collapse/) | 551.6 µs | 567.9 µs | **269.5 µs** |
| [`hydraulic_erosion`](hydraulic_erosion/) | 719.1 µs | 870.7 µs | **684.8 µs** |
| [`diamond_square`](diamond_square/) | 306.1 µs | 316.1 µs | **184.5 µs** |
| [`fenwick`](fenwick/) | 220.2 µs | 234.6 µs | **212.4 µs** |
| [`segment_min`](segment_min/) | 460.4 µs | 450.5 µs | **383.2 µs** |
| [`prefix_trie`](prefix_trie/) | 225.7 µs | 224.1 µs | **169.0 µs** |
| [`disjoint_sets`](disjoint_sets/) | 165.7 µs | 167.2 µs | **110.8 µs** |
| [`window_max`](window_max/) | 156.6 µs | 173.9 µs | **122.1 µs** |
| [`open_counter`](open_counter/) | 195.0 µs | 198.0 µs | **171.3 µs** |
| [`lru_cache`](lru_cache/) | 111.9 µs | 115.6 µs | **83.8 µs** |
| [`rank_tree`](rank_tree/) | **497.3 µs** | 541.0 µs | 512.7 µs |
| [`event_heap`](event_heap/) | 174.4 µs | **171.0 µs** | 189.0 µs |
| [`sparse_table`](sparse_table/) | 181.6 µs | 195.9 µs | **158.0 µs** |
| [`z_search`](z_search/) | 269.9 µs | 269.6 µs | **175.4 µs** |
| [`manacher`](manacher/) | 161.1 µs | 160.9 µs | **110.8 µs** |
| [`glob_match`](glob_match/) | 109.1 µs | 150.4 µs | **66.1 µs** |
| [`burrows_wheeler`](burrows_wheeler/) | 69.4 µs | 119.6 µs | **67.0 µs** |
| [`lzss`](lzss/) | 475.4 µs | 485.1 µs | **447.1 µs** |
| [`move_to_front`](move_to_front/) | 234.4 µs | 248.3 µs | **228.3 µs** |
| [`packbits`](packbits/) | 152.1 µs | 155.8 µs | **122.0 µs** |
| [`csv_scan`](csv_scan/) | 84.9 µs | 80.2 µs | **68.0 µs** |
| [`utf8_decode`](utf8_decode/) | 207.4 µs | 209.3 µs | **179.3 µs** |
| [`parenthesis_span`](parenthesis_span/) | 110.6 µs | 110.9 µs | **74.8 µs** |
| [`critical_path`](critical_path/) | 176.4 µs | 181.9 µs | **120.7 µs** |
| [`strong_components`](strong_components/) | 302.2 µs | 297.8 µs | **156.7 µs** |
| [`bridges`](bridges/) | 272.8 µs | 278.3 µs | **125.6 µs** |
| [`bipartite_matching`](bipartite_matching/) | 81.9 µs | 83.9 µs | **68.4 µs** |
| [`max_flow`](max_flow/) | 45.6 µs | 48.3 µs | **39.0 µs** |
| [`pagerank`](pagerank/) | 69.4 µs | 73.0 µs | **57.5 µs** |
| [`greedy_coloring`](greedy_coloring/) | 252.1 µs | 263.1 µs | **106.1 µs** |
| [`triangle_count`](triangle_count/) | 237.4 µs | 244.5 µs | **163.5 µs** |
| [`reachability`](reachability/) | 92.5 µs | 59.1 µs | **44.6 µs** |
| [`euler_circuit`](euler_circuit/) | **224.0 µs** | 244.3 µs | 240.3 µs |
| [`stable_matching`](stable_matching/) | 181.4 µs | 189.8 µs | **74.1 µs** |
| [`hungarian`](hungarian/) | 260.7 µs | 299.4 µs | **239.5 µs** |
| [`interval_profit`](interval_profit/) | 242.6 µs | 215.3 µs | **213.4 µs** |
| [`first_fit`](first_fit/) | 157.6 µs | 160.4 µs | **74.3 µs** |
| [`coin_change`](coin_change/) | 112.5 µs | 117.8 µs | **79.1 µs** |
| [`rod_cut`](rod_cut/) | 90.8 µs | 154.2 µs | **76.1 µs** |
| [`optimal_bst`](optimal_bst/) | 65.3 µs | 102.0 µs | **55.3 µs** |
| [`set_cover`](set_cover/) | 346.6 µs | 339.9 µs | **77.2 µs** |
| [`job_deadlines`](job_deadlines/) | 162.9 µs | 158.7 µs | **62.1 µs** |
| [`flow_shop`](flow_shop/) | 284.3 µs | 281.3 µs | **219.9 µs** |
| [`bollinger`](bollinger/) | 48.4 µs | 47.1 µs | **34.3 µs** |
| [`rsi`](rsi/) | 60.3 µs | 67.6 µs | **49.7 µs** |
| [`macd`](macd/) | 51.9 µs | 52.9 µs | **33.9 µs** |
| [`volume_bars`](volume_bars/) | 120.7 µs | 107.0 µs | **81.4 µs** |
| [`drawdown`](drawdown/) | 113.2 µs | 106.9 µs | **36.7 µs** |
| [`trailing_stop`](trailing_stop/) | 104.0 µs | 117.8 µs | **43.2 µs** |
| [`fifo_pnl`](fifo_pnl/) | 185.4 µs | 175.9 µs | **150.8 µs** |
| [`order_book`](order_book/) | 231.9 µs | 248.9 µs | **195.3 µs** |
| [`rolling_beta`](rolling_beta/) | 144.8 µs | 154.0 µs | **62.6 µs** |
| [`grid_strategies`](grid_strategies/) | 278.6 µs | 275.9 µs | **260.2 µs** |
| [`fir`](fir/) | 85.6 µs | 113.5 µs | **42.1 µs** |
| [`biquad`](biquad/) | 120.3 µs | 130.3 µs | **80.3 µs** |
| [`resample`](resample/) | 55.2 µs | 56.7 µs | **34.4 µs** |
| [`pitch_lag`](pitch_lag/) | 78.5 µs | 80.0 µs | **50.1 µs** |
| [`haar`](haar/) | 93.1 µs | 102.2 µs | **62.0 µs** |
| [`goertzel`](goertzel/) | 381.6 µs | 389.8 µs | **376.3 µs** |
| [`adpcm`](adpcm/) | 182.4 µs | 199.0 µs | **149.8 µs** |
| [`echo_cancel`](echo_cancel/) | 150.5 µs | 153.4 µs | **134.7 µs** |
| [`compressor`](compressor/) | 179.7 µs | 134.2 µs | **88.9 µs** |
| [`reverb`](reverb/) | 104.9 µs | 106.9 µs | **59.6 µs** |
| [`traffic_ring`](traffic_ring/) | 74.1 µs | 110.0 µs | **48.9 µs** |
| [`sandpile`](sandpile/) | 150.6 µs | 201.1 µs | **86.9 µs** |
| [`forest_fire`](forest_fire/) | 566.7 µs | 546.1 µs | **521.3 µs** |
| [`epidemic`](epidemic/) | 108.4 µs | 154.3 µs | **105.0 µs** |
| [`diffusion_walk`](diffusion_walk/) | 1,195.2 µs | 1,816.6 µs | **452.9 µs** |
| [`ising`](ising/) | 1,772.5 µs | 1,757.8 µs | **1,181.9 µs** |
| [`coupled_phases`](coupled_phases/) | 126.9 µs | 135.1 µs | **97.9 µs** |
| [`queue_servers`](queue_servers/) | 350.1 µs | 361.3 µs | **171.4 µs** |
| [`pid_plant`](pid_plant/) | 106.4 µs | 127.6 µs | **96.4 µs** |
| [`string_wave`](string_wave/) | 63.4 µs | 61.3 µs | **55.5 µs** |
| [`kmeans`](kmeans/) | **62.0 µs** | 70.2 µs | 64.6 µs |
| [`k_neighbors`](k_neighbors/) | 63.8 µs | 88.0 µs | **61.9 µs** |
| [`perceptron`](perceptron/) | 77.8 µs | 123.3 µs | **56.3 µs** |
| [`ridge_regression`](ridge_regression/) | 54.1 µs | 64.1 µs | **35.4 µs** |
| [`som`](som/) | 224.6 µs | 215.0 µs | **146.6 µs** |
| [`decision_stump`](decision_stump/) | 310.9 µs | 315.4 µs | **129.3 µs** |
| [`dbscan`](dbscan/) | 112.2 µs | 189.9 µs | **102.6 µs** |
| [`viterbi`](viterbi/) | 114.1 µs | 123.1 µs | **99.5 µs** |
| [`naive_bayes`](naive_bayes/) | 58.8 µs | 95.8 µs | **35.6 µs** |
| [`matrix_factor`](matrix_factor/) | 97.9 µs | 130.6 µs | **74.4 µs** |
| [`sparse_matvec`](sparse_matvec/) | 312.5 µs | 317.6 µs | **175.6 µs** |
| [`conjugate_gradient`](conjugate_gradient/) | 112.8 µs | 124.7 µs | **110.1 µs** |
| [`thomas`](thomas/) | 144.3 µs | 146.9 µs | **95.1 µs** |
| [`householder_qr`](householder_qr/) | 49.9 µs | 50.1 µs | **27.4 µs** |
| [`natural_spline`](natural_spline/) | 39.8 µs | 37.9 µs | **33.0 µs** |
| [`simpson`](simpson/) | 116.1 µs | 116.9 µs | **34.4 µs** |
| [`lorenz_rk4`](lorenz_rk4/) | 162.9 µs | 163.4 µs | **160.9 µs** |
| [`bisect_roots`](bisect_roots/) | 449.4 µs | 456.6 µs | **113.6 µs** |
| [`barycentric`](barycentric/) | 92.9 µs | 93.1 µs | **65.4 µs** |
| [`power_iteration`](power_iteration/) | 80.4 µs | 79.9 µs | **59.6 µs** |
| [`point_in_polygon`](point_in_polygon/) | 115.5 µs | 91.2 µs | **48.0 µs** |
| [`hull`](hull/) | 46.8 µs | 49.1 µs | **43.8 µs** |
| [`segment_intersections`](segment_intersections/) | 484.3 µs | 512.3 µs | **127.0 µs** |
| [`line_clip`](line_clip/) | 338.8 µs | 248.6 µs | **175.1 µs** |
| [`bezier_length`](bezier_length/) | 69.0 µs | 70.3 µs | **66.4 µs** |
| [`closest_pair`](closest_pair/) | 50.0 µs | 106.9 µs | **49.6 µs** |
| [`bresenham`](bresenham/) | 287.0 µs | 331.5 µs | **260.0 µs** |
| [`simplify_path`](simplify_path/) | 111.9 µs | 245.7 µs | **89.7 µs** |
| [`rotated_boxes`](rotated_boxes/) | 151.5 µs | 146.5 µs | **106.4 µs** |
| [`hough_lines`](hough_lines/) | 199.1 µs | 238.8 µs | **186.4 µs** |
