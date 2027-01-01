# Paired 200 — Rust vs Blood vs Whizzler

200 standalone compute benchmarks with identical Rust (`main.rs`) and Blood (`src/<name>.blood`) implementations, each in its own folder.

Measured single-threaded on Apple M4 Pro (`rustc 1.101.0 -Copt-level=3`, Blood `0.0.20 --release --opt 3`, Whizzler `6ca45154` (2027-01-01) with zero LLVM fallbacks). Every benchmark produced bit-identical checksums across all three builds.

| Summary (200 benchmarks) | Rust time | Blood time | Whizzler time |
| --- | ---: | ---: | ---: |
| **Total median time** | 69.85 ms | 72.98 ms | **49.98 ms** |
| **Whizzler faster** | **189 / 200** (−28.4%) | **196 / 200** (−31.5%) | — |

## Run them yourself

```sh
python3 bench/paired200 --case mandelbrot --trials 6
python3 bench/paired200 --trials 6
python3 bench/paired200 --verify-only
```

## All 200 benchmarks

| Name | Rust time | Blood time | Whizzler time |
| --- | ---: | ---: | ---: |
| [`mandelbrot`](mandelbrot/) | 528.2 µs | 535.8 µs | **174.9 µs** |
| [`julia`](julia/) | 442.5 µs | 443.1 µs | **171.5 µs** |
| [`burning_ship`](burning_ship/) | 1,030.4 µs | 1,026.8 µs | **297.1 µs** |
| [`newton`](newton/) | 365.5 µs | 381.7 µs | **302.5 µs** |
| [`mandelbulb`](mandelbulb/) | 1,850.7 µs | 1,823.0 µs | **1,107.3 µs** |
| [`sierpinski`](sierpinski/) | 20.4 µs | 22.2 µs | **7.1 µs** |
| [`koch_snowflake`](koch_snowflake/) | 122.2 µs | 123.1 µs | **74.8 µs** |
| [`dragon`](dragon/) | 125.0 µs | 128.5 µs | **47.5 µs** |
| [`barnsley_fern`](barnsley_fern/) | 238.4 µs | 232.9 µs | **154.3 µs** |
| [`fractal_tree`](fractal_tree/) | 62.2 µs | 64.5 µs | **45.6 µs** |
| [`boids`](boids/) | 221.5 µs | 192.3 µs | **187.8 µs** |
| [`murmuration`](murmuration/) | 475.3 µs | 478.5 µs | **458.2 µs** |
| [`ant_colony`](ant_colony/) | 857.5 µs | 870.1 µs | **699.4 µs** |
| [`particle_swarm`](particle_swarm/) | 347.3 µs | 356.8 µs | **262.6 µs** |
| [`predator_prey`](predator_prey/) | 133.1 µs | 136.5 µs | **118.5 µs** |
| [`bee_colony`](bee_colony/) | 446.1 µs | 441.6 µs | **332.6 µs** |
| [`firefly`](firefly/) | 1,174.2 µs | 1,164.7 µs | **1,055.1 µs** |
| [`physarum`](physarum/) | 410.3 µs | 452.4 µs | **248.2 µs** |
| [`vicsek`](vicsek/) | 201.6 µs | 194.9 µs | **180.5 µs** |
| [`game_of_life`](game_of_life/) | 908.8 µs | 745.5 µs | **112.1 µs** |
| [`bfs`](bfs/) | 23.0 µs | 23.5 µs | **22.0 µs** |
| [`dfs`](dfs/) | 17.3 µs | 20.0 µs | **16.8 µs** |
| [`dijkstra`](dijkstra/) | 1,152.1 µs | 1,353.0 µs | **982.1 µs** |
| [`astar`](astar/) | 843.8 µs | 908.7 µs | **683.5 µs** |
| [`bidirectional_bfs`](bidirectional_bfs/) | **27.4 µs** | 30.5 µs | 29.2 µs |
| [`bellman_ford`](bellman_ford/) | 43.5 µs | 52.5 µs | **30.6 µs** |
| [`floyd_warshall`](floyd_warshall/) | 176.0 µs | 199.0 µs | **82.1 µs** |
| [`jump_point`](jump_point/) | 578.5 µs | 625.1 µs | **449.2 µs** |
| [`prim`](prim/) | 76.2 µs | 78.1 µs | **35.5 µs** |
| [`kruskal`](kruskal/) | 87.2 µs | 90.8 µs | **53.5 µs** |
| [`n_queens`](n_queens/) | 775.8 µs | 788.3 µs | **0.1 µs** |
| [`sudoku`](sudoku/) | 549.4 µs | 724.7 µs | **477.2 µs** |
| [`hanoi`](hanoi/) | 114.7 µs | 91.6 µs | **87.6 µs** |
| [`knights_tour`](knights_tour/) | 10,213.2 µs | 8,473.4 µs | **8,312.5 µs** |
| [`fibonacci`](fibonacci/) | 79.4 µs | 110.8 µs | **54.0 µs** |
| [`ackermann`](ackermann/) | 436.7 µs | 457.8 µs | **0.0 µs** |
| [`alpha_beta`](alpha_beta/) | 221.1 µs | 251.1 µs | **211.7 µs** |
| [`dancing_links`](dancing_links/) | 426.4 µs | 547.0 µs | **314.6 µs** |
| [`recursive_maze`](recursive_maze/) | 28.2 µs | 29.7 µs | **25.8 µs** |
| [`traveling_salesman`](traveling_salesman/) | **60.3 µs** | 63.9 µs | 61.0 µs |
| [`n_body`](n_body/) | 273.4 µs | 265.7 µs | **208.2 µs** |
| [`barnes_hut`](barnes_hut/) | 1,724.1 µs | 1,796.0 µs | **1,694.9 µs** |
| [`sph`](sph/) | 412.5 µs | 410.1 µs | **285.4 µs** |
| [`verlet_cloth`](verlet_cloth/) | 1,176.5 µs | 1,205.0 µs | **1,099.0 µs** |
| [`lattice_boltzmann`](lattice_boltzmann/) | 288.9 µs | 289.8 µs | **249.0 µs** |
| [`molecular_dynamics`](molecular_dynamics/) | 135.1 µs | 110.4 µs | **108.6 µs** |
| [`falling_sand`](falling_sand/) | 183.4 µs | 184.4 µs | **135.0 µs** |
| [`spring_mass`](spring_mass/) | 43.8 µs | 40.8 µs | **37.8 µs** |
| [`double_pendulum`](double_pendulum/) | 460.9 µs | 459.3 µs | **429.7 µs** |
| [`particle_collision`](particle_collision/) | 233.0 µs | 676.8 µs | **148.5 µs** |
| [`ray_tracing`](ray_tracing/) | 604.5 µs | 606.3 µs | **594.1 µs** |
| [`path_tracing`](path_tracing/) | 1,482.5 µs | **1,472.7 µs** | 1,593.3 µs |
| [`ray_marching`](ray_marching/) | 1,427.9 µs | 1,375.4 µs | **1,022.9 µs** |
| [`rasterization`](rasterization/) | 246.7 µs | 404.2 µs | **234.3 µs** |
| [`marching_cubes`](marching_cubes/) | 130.1 µs | 123.4 µs | **116.2 µs** |
| [`perlin`](perlin/) | 71.4 µs | 91.1 µs | **35.6 µs** |
| [`simplex`](simplex/) | 137.4 µs | 165.2 µs | **133.5 µs** |
| [`voronoi`](voronoi/) | 774.8 µs | 917.1 µs | **720.2 µs** |
| [`delaunay`](delaunay/) | 182.8 µs | 246.9 µs | **162.7 µs** |
| [`bvh`](bvh/) | 279.4 µs | 307.3 µs | **269.0 µs** |
| [`quicksort`](quicksort/) | 327.3 µs | 321.8 µs | **308.5 µs** |
| [`merge_sort`](merge_sort/) | **417.4 µs** | 432.5 µs | 429.0 µs |
| [`heap_sort`](heap_sort/) | 200.9 µs | 201.5 µs | **195.3 µs** |
| [`radix_sort`](radix_sort/) | 63.3 µs | 64.5 µs | **39.3 µs** |
| [`timsort`](timsort/) | 324.3 µs | 338.0 µs | **236.1 µs** |
| [`bitonic_sort`](bitonic_sort/) | 930.4 µs | 835.6 µs | **418.3 µs** |
| [`shell_sort`](shell_sort/) | 613.7 µs | 604.4 µs | **538.0 µs** |
| [`counting_sort`](counting_sort/) | 141.0 µs | 143.9 µs | **115.4 µs** |
| [`quickselect`](quickselect/) | 72.8 µs | 74.8 µs | **57.0 µs** |
| [`binary_search`](binary_search/) | 73.5 µs | 80.0 µs | **56.3 µs** |
| [`levenshtein`](levenshtein/) | 329.3 µs | 339.2 µs | **222.3 µs** |
| [`lcs`](lcs/) | 199.4 µs | 181.6 µs | **139.9 µs** |
| [`smith_waterman`](smith_waterman/) | 473.6 µs | 482.5 µs | **347.1 µs** |
| [`needleman_wunsch`](needleman_wunsch/) | **323.8 µs** | 336.2 µs | 325.4 µs |
| [`dynamic_time_warping`](dynamic_time_warping/) | 334.2 µs | 337.0 µs | **201.9 µs** |
| [`knapsack`](knapsack/) | 162.3 µs | 262.0 µs | **63.1 µs** |
| [`matrix_chain`](matrix_chain/) | 266.8 µs | 312.6 µs | **205.0 µs** |
| [`kmp`](kmp/) | 379.6 µs | 383.3 µs | **263.2 µs** |
| [`aho_corasick`](aho_corasick/) | 325.6 µs | 353.3 µs | **172.0 µs** |
| [`boyer_moore`](boyer_moore/) | 354.4 µs | 352.6 µs | **185.6 µs** |
| [`gemm`](gemm/) | 143.7 µs | 173.9 µs | **110.4 µs** |
| [`fft`](fft/) | 78.1 µs | 80.7 µs | **60.4 µs** |
| [`dct`](dct/) | 214.1 µs | 224.7 µs | **205.3 µs** |
| [`gaussian_elimination`](gaussian_elimination/) | 147.9 µs | 150.8 µs | **113.4 µs** |
| [`lu`](lu/) | 185.7 µs | 157.4 µs | **120.7 µs** |
| [`cholesky`](cholesky/) | 211.0 µs | 217.1 µs | **134.7 µs** |
| [`jacobi`](jacobi/) | 153.9 µs | 174.9 µs | **139.1 µs** |
| [`gauss_seidel`](gauss_seidel/) | 669.3 µs | 686.1 µs | **444.2 µs** |
| [`monte_carlo_pi`](monte_carlo_pi/) | 1,183.8 µs | 1,733.8 µs | **229.1 µs** |
| [`sieve`](sieve/) | 275.8 µs | 240.5 µs | **157.8 µs** |
| [`gaussian_blur`](gaussian_blur/) | 103.3 µs | 115.4 µs | **62.9 µs** |
| [`sobel`](sobel/) | 99.9 µs | 255.9 µs | **62.3 µs** |
| [`canny`](canny/) | 341.8 µs | 398.3 µs | **304.7 µs** |
| [`median`](median/) | 690.2 µs | 725.7 µs | **157.7 µs** |
| [`flood_fill`](flood_fill/) | 169.4 µs | 191.6 µs | **147.6 µs** |
| [`seam_carving`](seam_carving/) | 645.5 µs | 1,322.1 µs | **566.6 µs** |
| [`gray_scott`](gray_scott/) | 346.0 µs | 352.6 µs | **304.8 µs** |
| [`wave_function_collapse`](wave_function_collapse/) | 548.1 µs | 553.5 µs | **276.8 µs** |
| [`hydraulic_erosion`](hydraulic_erosion/) | 741.0 µs | 858.0 µs | **691.2 µs** |
| [`diamond_square`](diamond_square/) | 311.0 µs | 311.8 µs | **192.9 µs** |
| [`fenwick`](fenwick/) | 220.1 µs | 220.8 µs | **202.3 µs** |
| [`segment_min`](segment_min/) | 464.7 µs | 462.0 µs | **404.0 µs** |
| [`prefix_trie`](prefix_trie/) | 226.1 µs | 230.5 µs | **182.2 µs** |
| [`disjoint_sets`](disjoint_sets/) | 168.1 µs | 168.0 µs | **114.5 µs** |
| [`window_max`](window_max/) | 159.6 µs | 162.0 µs | **125.2 µs** |
| [`open_counter`](open_counter/) | 210.2 µs | 207.8 µs | **176.5 µs** |
| [`lru_cache`](lru_cache/) | 118.4 µs | 114.5 µs | **86.0 µs** |
| [`rank_tree`](rank_tree/) | 522.0 µs | 558.1 µs | **507.3 µs** |
| [`event_heap`](event_heap/) | **174.3 µs** | 184.1 µs | 190.0 µs |
| [`sparse_table`](sparse_table/) | 201.3 µs | 198.7 µs | **157.8 µs** |
| [`z_search`](z_search/) | 275.1 µs | 270.4 µs | **170.9 µs** |
| [`manacher`](manacher/) | 166.3 µs | 171.6 µs | **113.6 µs** |
| [`glob_match`](glob_match/) | 102.7 µs | 148.2 µs | **65.2 µs** |
| [`burrows_wheeler`](burrows_wheeler/) | 72.5 µs | 122.4 µs | **67.8 µs** |
| [`lzss`](lzss/) | 472.5 µs | 498.6 µs | **346.9 µs** |
| [`move_to_front`](move_to_front/) | 243.1 µs | 248.1 µs | **222.2 µs** |
| [`packbits`](packbits/) | 155.4 µs | 154.6 µs | **113.7 µs** |
| [`csv_scan`](csv_scan/) | 86.1 µs | 89.0 µs | **63.4 µs** |
| [`utf8_decode`](utf8_decode/) | 212.4 µs | 216.1 µs | **185.5 µs** |
| [`parenthesis_span`](parenthesis_span/) | 115.4 µs | 116.3 µs | **80.0 µs** |
| [`critical_path`](critical_path/) | 166.6 µs | 172.1 µs | **118.5 µs** |
| [`strong_components`](strong_components/) | 314.3 µs | 311.3 µs | **152.5 µs** |
| [`bridges`](bridges/) | 285.5 µs | 292.8 µs | **132.7 µs** |
| [`bipartite_matching`](bipartite_matching/) | 82.7 µs | 84.9 µs | **70.9 µs** |
| [`max_flow`](max_flow/) | 46.7 µs | 50.0 µs | **40.5 µs** |
| [`pagerank`](pagerank/) | 77.5 µs | 77.7 µs | **59.4 µs** |
| [`greedy_coloring`](greedy_coloring/) | 275.3 µs | 266.0 µs | **108.1 µs** |
| [`triangle_count`](triangle_count/) | 266.4 µs | 266.2 µs | **176.4 µs** |
| [`reachability`](reachability/) | 92.8 µs | 61.6 µs | **54.4 µs** |
| [`euler_circuit`](euler_circuit/) | 265.7 µs | **261.6 µs** | 262.7 µs |
| [`stable_matching`](stable_matching/) | 192.2 µs | 200.3 µs | **78.4 µs** |
| [`hungarian`](hungarian/) | 269.7 µs | 298.5 µs | **244.0 µs** |
| [`interval_profit`](interval_profit/) | 256.3 µs | 214.1 µs | **212.1 µs** |
| [`first_fit`](first_fit/) | 157.8 µs | 160.9 µs | **78.3 µs** |
| [`coin_change`](coin_change/) | 118.5 µs | 132.5 µs | **84.8 µs** |
| [`rod_cut`](rod_cut/) | 92.7 µs | 157.6 µs | **75.4 µs** |
| [`optimal_bst`](optimal_bst/) | 69.3 µs | 103.4 µs | **58.2 µs** |
| [`set_cover`](set_cover/) | 356.9 µs | 367.9 µs | **83.9 µs** |
| [`job_deadlines`](job_deadlines/) | 162.1 µs | 173.7 µs | **64.0 µs** |
| [`flow_shop`](flow_shop/) | 299.9 µs | 300.0 µs | **245.2 µs** |
| [`bollinger`](bollinger/) | 51.2 µs | 51.1 µs | **35.0 µs** |
| [`rsi`](rsi/) | 72.7 µs | 68.4 µs | **51.1 µs** |
| [`macd`](macd/) | 51.9 µs | 52.3 µs | **33.8 µs** |
| [`volume_bars`](volume_bars/) | 117.9 µs | 117.1 µs | **76.2 µs** |
| [`drawdown`](drawdown/) | 108.2 µs | 106.9 µs | **37.0 µs** |
| [`trailing_stop`](trailing_stop/) | 118.7 µs | 112.3 µs | **45.5 µs** |
| [`fifo_pnl`](fifo_pnl/) | 188.0 µs | 187.4 µs | **152.6 µs** |
| [`order_book`](order_book/) | 243.8 µs | 247.2 µs | **200.1 µs** |
| [`rolling_beta`](rolling_beta/) | 145.3 µs | 161.1 µs | **67.8 µs** |
| [`grid_strategies`](grid_strategies/) | 277.7 µs | 296.4 µs | **264.2 µs** |
| [`fir`](fir/) | 89.7 µs | 118.0 µs | **45.2 µs** |
| [`biquad`](biquad/) | 131.2 µs | 134.3 µs | **87.6 µs** |
| [`resample`](resample/) | 57.1 µs | 58.3 µs | **38.6 µs** |
| [`pitch_lag`](pitch_lag/) | 78.1 µs | 78.9 µs | **45.6 µs** |
| [`haar`](haar/) | 101.8 µs | 102.1 µs | **63.0 µs** |
| [`goertzel`](goertzel/) | **398.8 µs** | 407.8 µs | 401.2 µs |
| [`adpcm`](adpcm/) | 175.7 µs | 203.1 µs | **151.8 µs** |
| [`echo_cancel`](echo_cancel/) | 150.0 µs | 154.0 µs | **135.5 µs** |
| [`compressor`](compressor/) | 182.0 µs | 136.1 µs | **89.8 µs** |
| [`reverb`](reverb/) | 102.2 µs | 104.3 µs | **57.4 µs** |
| [`traffic_ring`](traffic_ring/) | 76.6 µs | 120.3 µs | **48.3 µs** |
| [`sandpile`](sandpile/) | 146.6 µs | 193.5 µs | **87.4 µs** |
| [`forest_fire`](forest_fire/) | 564.9 µs | 540.4 µs | **516.2 µs** |
| [`epidemic`](epidemic/) | 107.7 µs | 152.7 µs | **100.0 µs** |
| [`diffusion_walk`](diffusion_walk/) | 1,223.3 µs | 1,835.6 µs | **450.5 µs** |
| [`ising`](ising/) | 1,711.7 µs | 1,749.4 µs | **1,190.1 µs** |
| [`coupled_phases`](coupled_phases/) | 123.2 µs | 129.6 µs | **96.1 µs** |
| [`queue_servers`](queue_servers/) | 354.8 µs | 357.0 µs | **169.7 µs** |
| [`pid_plant`](pid_plant/) | **101.8 µs** | 122.7 µs | 102.2 µs |
| [`string_wave`](string_wave/) | 61.8 µs | 59.5 µs | **54.1 µs** |
| [`kmeans`](kmeans/) | **59.7 µs** | 66.4 µs | 60.9 µs |
| [`k_neighbors`](k_neighbors/) | **61.7 µs** | 84.1 µs | 64.4 µs |
| [`perceptron`](perceptron/) | 74.0 µs | 122.4 µs | **56.7 µs** |
| [`ridge_regression`](ridge_regression/) | 51.7 µs | 61.7 µs | **34.8 µs** |
| [`som`](som/) | 212.1 µs | 209.8 µs | **140.9 µs** |
| [`decision_stump`](decision_stump/) | 294.3 µs | 310.2 µs | **120.8 µs** |
| [`dbscan`](dbscan/) | 110.6 µs | 200.0 µs | **102.8 µs** |
| [`viterbi`](viterbi/) | 109.0 µs | 124.0 µs | **100.6 µs** |
| [`naive_bayes`](naive_bayes/) | 58.1 µs | 93.5 µs | **33.4 µs** |
| [`matrix_factor`](matrix_factor/) | 96.4 µs | 135.9 µs | **75.2 µs** |
| [`sparse_matvec`](sparse_matvec/) | 304.4 µs | 311.3 µs | **175.8 µs** |
| [`conjugate_gradient`](conjugate_gradient/) | 109.1 µs | 127.9 µs | **105.6 µs** |
| [`thomas`](thomas/) | 146.2 µs | 138.8 µs | **94.1 µs** |
| [`householder_qr`](householder_qr/) | 48.1 µs | 53.1 µs | **27.5 µs** |
| [`natural_spline`](natural_spline/) | 37.8 µs | 38.2 µs | **32.3 µs** |
| [`simpson`](simpson/) | 111.8 µs | 107.5 µs | **34.4 µs** |
| [`lorenz_rk4`](lorenz_rk4/) | 166.7 µs | **160.4 µs** | 162.1 µs |
| [`bisect_roots`](bisect_roots/) | 420.0 µs | 431.3 µs | **109.6 µs** |
| [`barycentric`](barycentric/) | 91.0 µs | 91.8 µs | **64.7 µs** |
| [`power_iteration`](power_iteration/) | 79.4 µs | 78.5 µs | **57.6 µs** |
| [`point_in_polygon`](point_in_polygon/) | 125.0 µs | 90.8 µs | **49.7 µs** |
| [`hull`](hull/) | 48.0 µs | 51.3 µs | **45.3 µs** |
| [`segment_intersections`](segment_intersections/) | 492.8 µs | 518.3 µs | **130.0 µs** |
| [`line_clip`](line_clip/) | 358.3 µs | 279.7 µs | **188.0 µs** |
| [`bezier_length`](bezier_length/) | 71.7 µs | 72.0 µs | **67.3 µs** |
| [`closest_pair`](closest_pair/) | **50.1 µs** | 109.4 µs | 51.1 µs |
| [`bresenham`](bresenham/) | 300.2 µs | 362.4 µs | **277.1 µs** |
| [`simplify_path`](simplify_path/) | 122.3 µs | 244.5 µs | **102.4 µs** |
| [`rotated_boxes`](rotated_boxes/) | 155.6 µs | 157.4 µs | **108.5 µs** |
| [`hough_lines`](hough_lines/) | 218.6 µs | 254.7 µs | **190.1 µs** |
