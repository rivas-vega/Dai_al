Goal

Method

Result
Key
All

Goal
Page 1
This leads to the challenging problem of estimating a Riemannian metric that is compatible with the DWI data, i.e., a metric such that the geodesic curves represent individual fiber tracts of the connectomics.

Result
Page 1
Our method achieves excellent performance in the alignment of geodesics with white matter pathways and tackles a long-standing issue in previous geodesic tractography methods: the inability to recover crossing fibers with high fidelity.

Goal
Page 3
In this paper, we show for the first time how one can leverage deep neural networks (DNNs) to estimate a metric structure of the brain that can accommodate fiber crossings, i.e., multiple fiber directions, which is a natural modeling tool to infer the shape of the brain from DWI.

Method
Page 3
We reduce the problem of estimating a Riemannian metric given tractography estimated from DWI, to that of solving a highly nonlinear set of partial differential equations (PDEs) of the form Lg(x) = f (x), x ∈ Ω ⊂ R n , where f (x) is the given data, and L is a non-linear differential operator.

Method
Page 3
This allows us to leverage deep learning frameworks that have been proposed for solving such PDEs precisely, where we use convolution encoder-decoder neural networks (CEDNNs) [ 29] for representing the solution space.

Method
Page 4
We are now able to formulate the inverse problem studied in this paper as: Regularized, inexact metric estimation: Given vector fields v i ∈ X(M ), i ∈ {1, . . . , m}, find the Riemannian metric g on M that minimizes the energy functional E(g) = m ∑ i=1 ‖∇ g v i v i − σ i v i ‖ 2 + α Reg(g), (1) where α > 0 is a weight parameter.

Method
Page 5
Metric Estimation via Neural Networks: We will now present a novel deep learning framework [29 ] for solving the inverse problem formulated above, which employs a convolutional encoder-decoder neural network (CEDNN) approach to construct the multi-scale features from high-dimensional input.

Method
Page 5
CEDNN takes the whole spatially discretized vector fields as the input and outputs the entire metric field which minimizes Eq. (1).

Method
Page 7
In our first experiment, we compared the geodesic-white-matter-pathway alignment of the proposed method to state-of-the-art geodesic tractography methods: the inverted diffusion tensor metric [17], the adjugate of the diffusion tensor [11], and the conformal metric [12].

Method
Page 7
On each brain slice, we uniformly cast 400 seed points in the genu of corpus callosum region, where all the seed points are chosen to be non-grid points with the corresponding vectors being obtained by bi-linear interpolation, i.e., these vectors have never been seen by the network.

Result
Page 8
The boxplot demonstrates our method outperforms the other three methods in terms of both mean and median of mean min errors by a large margin. 4.2 2D Synthetic “Braid” In this section, we aim to compare the metric estimation ability of CEDNNs with a baseline physics-informed neural networks (PINNs) [ 18] implementation, where we pay particular attention to the ability of representing crossing fibers.

Result
Page 9
In addition, we configured the PINN with Fourier embedding [ 22] and Siren activation functions [ 20], which boosted the performance of the PINN in a considerable magnitude, yet still underperforming CEDNN by orders of magnitudes: in Fig. 4, it is noticeable that the CEDNN converges much faster to a significantly lower residual loss despite the fact that PINN enjoys about the same amount of parameters as the CEDNN.

Result
Page 9
Fig. 3 shows the metric fields g P (Fig. 3(c)) and g C (Fig. 3(d)) estimated by PINN and CEDNN respectively and the alignment of ground truth integral curves (black) and geodesics (indigo) associated with the estimated metric: the geodesics on the metric g C align notably closer to the ground truth integral curves than the one on g P .

Result
Page 9
In addition to the excellent integral-curve-geodesic alignment, the CEDNN-estimated metric behaves as expected even at the crossing region — the geodesics are not confounded at the crossing. 4.3 3D Brains and Crossing Fibers In this experiment, we validated our method’s ability to estimate 3D crossingfiber regions in brain DWI from several HCP subjects.

Method
Page 9
We first reconstructed the vector fields through the GQI method [ 27] in DSI Studio with a diffusion sampling length ratio of 1.25.

Method
Page 9
A whole-brain Riemannian metric was estimated by a CEDNN featuring 40, 30, and 40 dense layers in each dense block.

Method
Page 9
The model was trained with an initial learning rate of 3×10 −4 for a total of 1×10 4 iterations.

Result
Page 10
In the bottom row of Fig. 5, we showcase the ability of geodesic tractography with our estimated metric to successfully distinguish two crossing fibers: the forceps minor and frontal projection tracts.

Result
Page 11
Modeling the Shape of the Brain Connectome via Deep Neural Networks 11 thus we do not believe that the adaptivity of the models limits the applicability of our method, as the total training time for a single 3D brain is less than 30 minutes in our setup.