module TestSymBanded

using ArrayLayouts
using BandedMatrices
import BandedMatrices: MemoryLayout, SymmetricLayout, HermitianLayout, BandedColumns, isbanded
using CliqueTrees: CliqueTrees
using FillArrays
using GenericLinearAlgebra
using LinearAlgebra
using Random
using Test

@testset "Implicit diagonal in symmetric band storage" begin
    for (wrap, offdiag) in ((Symmetric, 2.0), (Hermitian, 2.0 + im)), dir in (1, -1)
        A = BandedMatrix(dir => fill(offdiag, 5), 2dir => fill(offdiag, 4))
        x = eltype(A).(1:6)
        D = BandedMatrix(0 => x)
        for uplo in (:U, :L)
            S = wrap(A, uplo)
            reference = wrap(Matrix(A), uplo)
            @test eigvals(S) ≈ eigvals(reference)
            @test S * x ≈ reference * x
            @test eigvals(S, wrap(D, uplo)) ≈ eigvals(reference, wrap(Matrix(D), uplo))
        end
    end

    for (dir, uplo) in ((1, :U), (-1, :L))
        dest = BandedMatrix(dir => zeros(5))
        src = BandedMatrix(dir => collect(1.0:5.0))
        copyto!(Symmetric(dest, uplo), Symmetric(src, uplo))
        @test Matrix(dest) == Matrix(src)
    end
end

@testset "Symmetric" begin
    @testset "UnitRange" begin
        A = brand(100,100,3,2)
        S = Symmetric(A)
        @test S[3:10,4:11] == Symmetric(Matrix(A))[3:10,4:11]
    end

    @testset "Sym of degenerate bands" begin
        A = SymTridiagonal(zeros(8), fill(0.5,7))
        B = Symmetric(BandedMatrix(1 => fill(0.5,7)))
        @test A ≈ B
        @test BandedMatrices.inbands_getindex(B, 1, 1) == 0
        @test BandedMatrices.inbands_getindex(B, 1, 2) == BandedMatrices.inbands_getindex(B, 2, 1) == 0.5
    end

    A = Symmetric(brand(10,10,1,2))
    @test isbanded(A)
    @test BandedMatrix(A) == A
    @test bandwidth(A) == bandwidth(A,1) == bandwidth(A,2) ==  2
    @test bandwidths(A) == bandwidths(BandedMatrix(A)) == (2,2)
    @test MemoryLayout(typeof(A)) == SymmetricLayout{BandedColumns{DenseColumnMajor}}()

    @test A[1,2] == A[2,1]
    @test A[1,4] == 0
    x=rand(10)
    @test A*x ≈ Matrix(A)*x
    y = similar(x)
    @test all(A*x .=== muladd!(1.0,A,x,0.0,similar(x)) .===
                BLAS.sbmv!('U', 2, 1.0, parent(A).data, x, 0.0, similar(x)))

    @test A[2:10,1:9] isa BandedMatrix
    @test isempty(A[1:0,1:9])
    @test isempty(A[1:9,1:0])
    @test isempty(A[1:0,1:0])

    @test [A[k,j] for k=2:10, j=1:9] == A[2:10,1:9]
    A = Symmetric(brand(10,10,1,2),:L)
    @test isbanded(A)
    @test BandedMatrix(A) == A
    @test bandwidth(A) == bandwidth(A,1) == bandwidth(A,2) ==  1
    @test bandwidths(A) == bandwidths(BandedMatrix(A)) == (1,1)
    @test MemoryLayout(typeof(A)) == SymmetricLayout{BandedColumns{DenseColumnMajor}}()

    @test A[1,2] == A[2,1]
    @test A[1,3] == 0
    @test A[2:10,1:9] isa BandedMatrix
    @test [A[k,j] for k=2:10, j=1:9] == A[2:10,1:9]

    x=rand(10)
    @test A*x ≈ Matrix(A)*x
    y = similar(x)
    @test all(A*x .=== muladd!(1.0,A,x,0.0,y) .===
                BLAS.sbmv!('L', 1, 1.0, view(parent(A).data,3:4,:), x, 0.0, similar(x)))

    @test norm(A) ≈ norm(Matrix(A))
    @test cond(A) ≈ cond(Matrix(A))

    # (generalized) eigen & eigvals
    Random.seed!(0)

    @testset for T in (Float32, Float64)
        A = brand(T, 10, 10, 2, 4)
        std = eigvals(Symmetric(Matrix(A)))
        @test eigvals(Symmetric(A)) ≈ std
        @test eigvals(Symmetric(A), 2:4) ≈ std[2:4]
        @test eigvals(Symmetric(A), 1, 2) ≈ std[1 .<= std .<= 2]
        @test eigvals!(copy(Symmetric(A))) ≈ std
        @test eigvals!(copy(Symmetric(A)), 2:4) ≈ std[2:4]
        @test eigvals!(copy(Symmetric(A)), 1, 2) ≈ std[1 .<= std .<= 2]

        @test eigvals(Symmetric(A, :L)) ≈ eigvals(Symmetric(Matrix(A), :L))
    end

    A = brand(ComplexF64, 20, 20, 4, 0)
    @test Symmetric(A)[2:10,1:9] isa BandedMatrix
    @test Hermitian(A)[2:10,1:9] isa BandedMatrix
    @test isempty(Hermitian(A)[1:0,1:9])
    @test isempty(Hermitian(A)[1:0,1:0])
    @test isempty(Hermitian(A)[1:9,1:0])
    @test [Symmetric(A)[k,j] for k=2:10, j=1:9] == Symmetric(A)[2:10,1:9]
    @test [Hermitian(A)[k,j] for k=2:10, j=1:9] == Hermitian(A)[2:10,1:9]

    A = Symmetric(brand(Float64, 10, 10, 2, 4))
    F = eigen(A)
    Λ, Q = F
    @test Q'Matrix(A)*Q ≈ Diagonal(Λ)
    FD = convert(Eigen{Float64, Float64, Matrix{Float64}, Vector{Float64}}, F)
    @test FD.vectors'Matrix(A)*FD.vectors ≈ Diagonal(F.values)

    MQ = Matrix(Q)
    @test Q[axes(Q,1),1:3] ≈ MQ[axes(Q,1),1:3]
    @test Q[:,1:3] ≈ MQ[:,1:3]
    @test Q[:,3] ≈ MQ[:,3]
    @test Q[1,2] ≈ MQ[1,2]

    F = eigen(A, 2:4)
    Λ, Q = F
    QM = Matrix(Q)
    AM = Matrix(A)
    @test Q' * AM * Q ≈ Diagonal(Λ)
    # explicit mul tests
    @test AM * Q ≈ AM * QM
    @test transpose(Q) * AM ≈ transpose(QM) * AM
    @test adjoint(Q) * AM ≈ adjoint(QM) * AM

    F = eigen(A, 1, 2)
    Λ, Q = F
    @test Q' * AM * Q ≈ Diagonal(Λ)

    # contrived test with an empty Givens rotation vector
    B = BandedMatrices.BandedEigenvectors(LinearAlgebra.Givens{Float64}[], rand(4,4), zeros(4))
    x = rand(4)
    @test B' * x ≈ Matrix(B)' * x

    function An(T::Type, N::Int)
        A = Symmetric(BandedMatrix(Zeros{T}(N,N), (0, 2)))
        for n = 0:N-1
            parent(A).data[3,n+1] = T((n+1)*(n+2))
        end
        A
    end

    function Bn(T::Type, N::Int)
        B = Symmetric(BandedMatrix(Zeros{T}(N,N), (0, 2)))
        for n = 0:N-1
            parent(B).data[3,n+1] = T(2*(n+1)*(n+2))/T((2n+1)*(2n+5))
        end
        for n = 0:N-3
            parent(B).data[1,n+3] = -sqrt(T((n+1)*(n+2)*(n+3)*(n+4))/T((2n+3)*(2n+5)*(2n+5)*(2n+7)))
        end
        B
    end

    @testset for T in (Float32, Float64)
        A = An(T, 100)
        B = Bn(T, 100)

        AM = Matrix(A)

        λ = eigvals(A, B)
        @test λ ≈ eigvals(Symmetric(AM), Symmetric(Matrix(B)))

        err = λ*(T(2)/π)^2 ./ (1:length(λ)).^2 .- 1

        @test norm(err[1:40]) < 100eps(T)

        Λ, V = eigen(A, B)
        @test V'AM*V ≈ Diagonal(Λ)
        @test V'Matrix(B)*V ≈ I

        VM = Matrix(V)

        @testset "indexing" begin
            @test V[axes(V,1),1:3] ≈ VM[axes(V,1),1:3]
            @test V[:,1:3] ≈ VM[:,1:3]
            @test V[:,3] ≈ VM[:,3]
            @test V[axes(V,1),3] ≈ VM[axes(V,1),3]
            @test V[1,2] ≈ VM[1,2]
        end

        @testset "mul/div" begin
            @test AM * V ≈ AM * VM
            @test V * AM ≈ VM * AM
            x = rand(T, size(V,2))
            @test ldiv!(similar(x), V, x) ≈ ldiv!(similar(x), factorize(VM), x)

            z = OneElement{T}(4, size(V,2))
            @test V * z ≈ V * Vector(z)
        end
    end

    @testset "eigen with mismatched parent bandwidths" begin
        # A is diagonal
        function eigencheck(SA, SB)
            λS, VS = eigen(SA, SB)
            λ, V = eigen(Matrix(SA), Matrix(SB))
            @test λS ≈ λ ≈ eigvals(SA, SB)
            @test mapreduce((x,y) -> isapprox(abs.(x), abs.(y)), &, eachcol(V), eachcol(VS))
        end
        @testset for (A, uploA) in Any[
                    (BandedMatrix(0=>ones(5), 3=>ones(2)), :L),
                    (BandedMatrix(0=>ones(5), -3=>ones(2)), :U),
                ]
            SA = Symmetric(A, uploA)
            @testset for (B, uploB) in Any[
                        (BandedMatrix(-1=>ones(4), 0=>2ones(5)), :L),
                        (BandedMatrix(0=>2ones(5), 1=>ones(4)), :U),
                    ]
                SB = Symmetric(B, uploB)
                eigencheck(SA, SB)
            end
        end
        # A is non-diagonal. In this case, uplo must match
        @testset for uplo in [:L, :U]
            A = BandedMatrix(-1=>fill(0.1,3), 0=>4ones(5), 1=>fill(0.1,3))
            SA = Symmetric(A, uplo)
            B = BandedMatrix(0=>2ones(5), (uplo == :U ? 1 : -1)=>ones(4))
            SB = Symmetric(B, uplo)
            eigencheck(SA, SB)
        end
    end
end

@testset "Hermitian" begin
    T = ComplexF64
    A = Hermitian(brand(T,10,10,1,2))
    @test isbanded(A)
    @test BandedMatrix(A) == A
    @test bandwidth(A) == bandwidth(A,1) == bandwidth(A,2) ==  2
    @test bandwidths(A) == bandwidths(BandedMatrix(A)) == (2,2)
    @test MemoryLayout(typeof(A)) == HermitianLayout{BandedColumns{DenseColumnMajor}}()

    @test A[1,2] == conj(A[2,1])
    @test A[1,4] == 0
    x=rand(T,10)
    @test A*x ≈ Matrix(A)*x
    @test all(A*x .=== materialize!(MulAdd(one(T),A,x,zero(T),copy(x))) .===
                BLAS.hbmv!('U', 2, T(1.0), parent(A).data, x, T(0.0), similar(x)))

    A = Hermitian(brand(T,10,10,1,2),:L)
    @test isbanded(A)
    @test BandedMatrix(A) == A
    @test bandwidth(A) == bandwidth(A,1) == bandwidth(A,2) ==  1
    @test bandwidths(A) == bandwidths(BandedMatrix(A)) == (1,1)
    @test MemoryLayout(typeof(A)) == HermitianLayout{BandedColumns{DenseColumnMajor}}()

    @test A[1,2] == conj(A[2,1])
    @test A[1,3] == 0
    x=rand(T, 10)
    @test A*x ≈ Matrix(A)*x

    @test all(A*x .=== muladd!(one(T),A,x,zero(T),copy(x)) .===
                materialize!(MulAdd(one(T),A,x,zero(T),copy(x))) .===
                BLAS.hbmv!('L', 1, one(T), view(parent(A).data,3:4,:), x, zero(T), similar(x)))

    @testset "eigen" begin
        @testset for T in (Float32, Float64, ComplexF64, ComplexF32), uplo in (:L, :U)
            A = brand(T, 20, 20, 4, 2)
            std = eigvals(Hermitian(Matrix(A), uplo))
            @test eigvals(Hermitian(A, uplo)) ≈ std
            @test eigvals(Hermitian(A, uplo), 2:4) ≈ std[2:4]
            @test eigvals(Hermitian(A, uplo), 1, 2) ≈ std[1 .<= std .<= 2]
            @test eigvals(Hermitian(big.(A), uplo)) ≈ std
            @test eigvals!(copy(Hermitian(A, uplo))) ≈ std
            @test eigvals!(copy(Hermitian(A, uplo)), 2:4) ≈ std[2:4]
            @test eigvals!(copy(Hermitian(A, uplo)), 1, 2) ≈ std[1 .<= std .<= 2]
        end

        @testset for T in (Float32, Float64, ComplexF32, ComplexF64), uplo in (:L, :U)
            A = Hermitian(brand(T, 20, 20, 2, 4), uplo)
            MA = Hermitian(Matrix(A), uplo)
            λ1, v1 = eigen!(copy(A))
            λ2, v2 = eigen!(copy(MA))
            @test λ1 ≈ λ2
            @test v1' * MA * v1 ≈ Diagonal(λ1)

            λ3, v3 = eigen!(copy(A), 2:4)
            @test λ3 ≈ λ1[2:4]
            @test v3' * (MA * v3) ≈ Diagonal(λ3)

            λ4, v4 = eigen(A, 2:4)
            @test λ4 ≈ λ3
            @test v4' * (MA * v4) ≈ Diagonal(λ4)

            λ3, v3 = eigen!(copy(A), 1, 2)
            @test λ3 ≈ λ1[1 .<= λ1 .<= 2]
            @test v3' * (MA * v3) ≈ Diagonal(λ3)

            λ4, v4 = eigen!(copy(A), 1, 2)
            @test λ4 ≈ λ1[1 .<= λ1 .<= 2]
            @test v4' * (MA * v4) ≈ Diagonal(λ4)
        end
    end
end

@testset "LDLᵀ" begin
    for T in (Float16, Float32, Float64, BigFloat, Rational{BigInt})
        A = BandedMatrix{T}(undef,(10,10),(0,2))
        A[band(0)] .= 4
        A[band(1)] .= -one(T)/4
        A[band(2)] .= -one(T)/16
        SAU = Symmetric(A, :U)
        F = factorize(SAU)
        @test F isa LDLt
        b = collect(one(T):size(F, 1))
        x = Matrix(SAU)\b
        y = F\b
        @test x ≈ y
        A = BandedMatrix{T}(undef,(10,10),(2,0))
        A[band(0)] .= 4
        A[band(-1)] .= -one(T)/3
        A[band(-2)] .= -one(T)/9
        SAL = Symmetric(A, :L)
        x = Matrix(SAL)\b
        F = ldlt(SAL)
        y = F\b
        @test x ≈ y
        @test_throws DimensionMismatch F\[b;b]

        T ≠ Float16 && (@test det(F) ≈ det(SAL))
    end
    for T in (Int16, Int32, Int64, BigInt)
        A = BandedMatrix{T}(undef, (4,4), (1,1))
        A[band(0)] .= 3
        A[band(1)] .= 1
        F = ldlt(Symmetric(A))
        @test eltype(F) == float(T)
    end

    @testset "#175" begin
        A = BandedMatrix(0 => [1,2])
        F = ldlt(Symmetric(A))
        @test F.d == [1.,2.]
        @test F.D == Diagonal([1.,2.])
    end
end

@testset "Generalized eigenvalues" begin
    @testset "$W{$T}($Ua,$Ub)($n,$wa-$wb)" for (T,W) in (
                                        (Float32, Symmetric),
                                        (Float64, Symmetric),
                                        (Float32, Hermitian),
                                        (Float64, Hermitian),
                                        (ComplexF32, Hermitian),
                                        (ComplexF64, Hermitian),
                                       ),
        (Ua, Ub) in  ((:L,:L), (:U,:U)),
        (wa, wb) in ((2, 3), (3, 2)), n in (4,)
        #
        function sbmatrix(W, T, U, w, n)
            r = U == :L ? (0:-1:-w+1) : (0:w-1)
            band(k) = k => ones(T, n - abs(k)) * 2.0^-abs(k)
            W(BandedMatrix(band.(r)...), U)
        end
        A = sbmatrix(W, T, Ua, wa, n)
        B = sbmatrix(W, T, Ub, wb, n)
        AM, BM = Matrix.((A,B))
        @test eigvals(A, B) ≈ eigvals(AM, BM)
        
        Λ, V = eigen(A, B)
        VM = Matrix(V)
        Λ2, V2 = eigen(AM, BM)
        @test Λ ≈ Λ2
        @test VM' * AM * VM ≈ V2' * AM * V2
        @test VM' * AM * VM ≈ VM' * BM * VM * Diagonal(Λ)
    end
end

@testset "Cholesky" begin
    for T in (Float64, BigFloat)
        A = Symmetric(BandedMatrix(0 => one(T) ./ [12, 6, 6, 6, 12],
                                1 => ones(T,4) ./ 24))
        Ac = cholesky(A)

        @test Ac isa Cholesky{T,<:BandedMatrix{T}}
        @test Ac.U ≈ cholesky(Matrix(A)).U

        b = rand(T,size(A,1))
        @test Ac\b ≈ Matrix(A)\b
        @test Ac\b ≈ A\b
    end

    for T in (Float64, BigFloat)
        A = Symmetric(BandedMatrix(0 => one(T) ./ [12, 6, 6, 6, 12],
                                -1 => ones(T,4) ./ 24), :L)
        Ac = cholesky(A)

        @test Ac isa Cholesky{T,<:BandedMatrix{T}}
        @test Ac.L ≈ cholesky(Matrix(A)).L

        b = rand(T,size(A,1))
        @test Ac\b ≈ Matrix(A)\b
        @test Ac\b ≈ A\b
    end

    @testset ":L with stored upper bands" begin
        for T in (Float64, ComplexF64, BigFloat)
            Sym = T <: Complex ? Hermitian : Symmetric
            M = BandedMatrix(0 => fill(T(4), 10), 1 => fill(T(2), 9), -1 => fill(T(1), 9), 2 => fill(T(3), 8))
            A = Sym(M, :L)
            Ac = cholesky(A)
            @test Ac.uplo == 'L'
            @test Matrix(Ac.L) ≈ cholesky(Matrix(A)).L
            b = rand(T, size(A,1))
            @test Ac\b ≈ Matrix(A)\b
            B = rand(T, size(A,1), 2)
            @test Ac\B ≈ Matrix(A)\B
        end
    end

    let T = ComplexF64
        A = Hermitian(BandedMatrix(0 => one(T) ./ [12, 6, 6, 6, 12],
                                   1 => ones(T,4) ./ 24))
        Ac = cholesky(A)

        @test Ac isa Cholesky{T,<:BandedMatrix{T}}
        @test Ac.U ≈ cholesky(Matrix(A)).U

        b = rand(T,size(A,1))
        @test Ac\b ≈ Matrix(A)\b
        @test Ac\b ≈ A\b
    end

    B = BandedMatrix(1=>Float64[1:4;], 0=>Float64[1:5;], -1=>Float64[1:4;])
    @test isposdef(B) == isposdef(Matrix(B)) == false
    B = BandedMatrix(1=>Float64[1:4;], 0=>Float64[2:2:10;], -1=>Float64[1:4;])
    @test isposdef(B) == isposdef(Matrix(B)) == true

    @testset "Issue #450: Cholesky of a BandedMatrix's view" begin
        L = brand(10, 10, 2, 0) 
        B = BandedMatrix(Symmetric(L * L'));
        Bv = Symmetric(view(B, :, :))
        chol = cholesky(Bv)
        @test MemoryLayout(chol.U) isa TriangularLayout{'U', 'N', typeof(MemoryLayout(B))}
        @test MemoryLayout(chol.L) isa TriangularLayout{'L', 'N', typeof(MemoryLayout(B'))}
        @test isbanded(chol.L)
        @test isbanded(chol.U)
        cc = LinearAlgebra.cholcopy(Bv)
        @test cc isa Symmetric{Float64, typeof(B)}
        @test chol.U ≈ cholesky(Matrix(B)).U
        @test cc == B
    end

    @testset "lmul!" begin
        n = 20
        for T in (Float64, Float32, ComplexF64, BigFloat)
            Sym = T <: Complex ? Hermitian : Symmetric
            for (uplo, lu) in ((:U, (2,2)), (:U, (0,2)), (:L, (2,2)), (:L, (2,0)))
                B0 = brand(T, n, n, lu...)
                A = Sym(BandedMatrix(B0 + B0' + 2n*I, lu), uplo)
                C = cholesky(A)
                @test C isa Cholesky{T,<:BandedMatrix{T}}
                @test C.uplo == string(uplo)[1]
                AM = Matrix(A)
                x = rand(T, n)
                X = rand(T, n, 3)
                @test lmul!(C, copy(x)) ≈ AM * x
                @test lmul!(C, copy(X)) ≈ AM * X
                Y = copy(X)
                @test lmul!(C, view(Y, :, 2)) ≈ AM * X[:, 2]
                y = rand(T, 2n)
                ỹ = y[1:2:end]
                @test lmul!(C, view(y, 1:2:2n)) ≈ AM * ỹ
                @test lmul!(C, copy(x)) isa Vector{T}
                if T <: LinearAlgebra.BlasFloat
                    lmul!(C, x); lmul!(C, X)
                    @test @allocated(lmul!(C, x)) == 0
                    @test @allocated(lmul!(C, X)) == 0
                end
            end
        end
        C = cholesky(Symmetric(BandedMatrix(0 => fill(4.0, 5), 1 => ones(4))))
        @test lmul!(C, ComplexF64[1:5;]) ≈ Matrix(C) * (1:5)
        @test_throws DimensionMismatch lmul!(C, rand(4))
    end
end

@testset "symrcm" begin
    matrix = Int16[
        1 0 1 0 0 0 0 1 1
        0 1 1 0 0 1 1 1 0
        1 1 1 0 0 0 0 0 0
        0 0 0 1 0 0 0 1 1
        0 0 0 0 1 0 1 1 0
        0 1 0 0 0 1 1 0 0
        0 1 0 0 1 1 1 0 0
        1 1 0 1 1 0 0 1 0
        1 0 0 1 0 0 0 0 1
    ]

    bandedmatrix, perm, invp = symrcm(matrix)
    @test invp == invperm(perm)
    @test bandedmatrix == matrix[perm, perm]
    @test eltype(bandedmatrix) == eltype(matrix)

    # LFAT5
    matrix = Float32[
        0.608806    0.0          0.0         0.0       0.0        0.0       0.0         0.0        0.0       0.0          0.0      0.0        -0.304403   0.0
        0.0         1.57088      0.0       -94.2528    0.78544    0.0       0.0         0.0        0.0       0.0          0.0      0.0         0.0        0.0
        0.0         0.0      15080.4         0.0       0.0      -94.2528    0.0         0.0       94.2528    0.0      -7540.22     0.0         0.0        0.0
        0.0       -94.2528       0.0     15080.4       0.0       94.2528    0.0         0.0        0.0       0.0      -7540.22     0.0         0.0        0.0
        0.0         0.78544      0.0         0.0       3.14176    0.78544   0.0         0.0        0.0       0.0        -94.2528   0.0         0.0        0.0
        0.0         0.0        -94.2528     94.2528    0.78544    3.14176   0.0         0.0        0.0       0.78544      0.0      0.0         0.0        0.0
        0.0         0.0          0.0         0.0       0.0        0.0       1.25664f7   0.0        0.0       0.0          0.0     -6.2832f6    0.0       -6.2832f6
        0.0         0.0          0.0         0.0       0.0        0.0       0.0         0.608806   0.0       0.0          0.0      0.0        -0.304403   0.0
        0.0         0.0         94.2528      0.0       0.0        0.0       0.0         0.0        1.57088   0.78544      0.0      0.0         0.0        0.0
        0.0         0.0          0.0         0.0       0.0        0.78544   0.0         0.0        0.78544   3.14176     94.2528   0.0         0.0        0.0
        0.0         0.0      -7540.22    -7540.22    -94.2528     0.0       0.0         0.0        0.0      94.2528   15080.4      0.0         0.0        0.0
        0.0         0.0          0.0         0.0       0.0        0.0      -6.2832f6    0.0        0.0       0.0          0.0      1.25664f7   0.0        0.0
        -0.304403    0.0          0.0         0.0       0.0        0.0       0.0        -0.304403   0.0       0.0          0.0      0.0         0.608806   0.0
        0.0         0.0          0.0         0.0       0.0        0.0      -6.2832f6    0.0        0.0       0.0          0.0      0.0         0.0        1.25664f7
    ]

    bandedmatrix, perm, invp = symrcm(matrix)
    @test invp == invperm(perm)
    @test bandedmatrix == matrix[perm, perm]
    @test eltype(bandedmatrix) == eltype(matrix)
end

@testset "splitcholesky!" begin
    for T in (Float32, Float64, ComplexF32, ComplexF64)
        A = Hermitian(brand(T, 20, 20, 2, 4) + 10I)
        S = BandedMatrices.splitcholesky!(A)
        if T <: Real
            @test transpose(S) ≡ S'
        else
            @test_throws ArgumentError transpose(S)
        end
    end
end

end # module
