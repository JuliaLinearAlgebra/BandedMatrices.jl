module TestBroadcasting

using BandedMatrices, LinearAlgebra, ArrayLayouts, FillArrays, Random, SparseArrays, Test
import Base: BroadcastStyle
import Base.Broadcast: broadcasted
import BandedMatrices: BandedStyle, BandedRows, BandError, AdjOrTransStyle, AbstractBandedMatrix
import LinearAlgebra: AdjOrTrans

Random.seed!(0)

# broadcasting adjoints (transposes) of banded matrices alone stays an adjoint
# (transpose) of a banded matrix, and gives a banded matrix otherwise
isbandedadjoint(x) = x isa AdjOrTrans && parent(x) isa AbstractBandedMatrix
isbandedresult(R, args...) = all(isbandedadjoint, args) ?
    R isa AdjOrTrans && parent(R) isa BandedMatrix : R isa BandedMatrix

@testset "broadcasting" begin
    @testset "general" begin
        n = 1000
        for (l,u) in ((1,1), (0,0), (1,0), (0,1), (2,-1), (-1,2), (-2,2), (-2,1))
            A = brand(n,n,l,u)
            B = Matrix{Float64}(undef, n,n)
            B .= exp.(A)
            @test B == exp.(Matrix(A)) == exp.(A)

            @test exp.(A) isa BandedMatrix
            @test bandwidths(exp.(A)) == (n-1,n-1)

            C = similar(A)
            @test_throws BandError C .= exp.(A)

            @test identity.(A) == A
            @test identity.(A) isa BandedMatrix
            @test bandwidths(identity.(A)) == bandwidths(A)

            @test (z -> exp(z)-1).(A) ≈ (z -> exp(z)-1).(Matrix(A)) # for some reason == is breaking on Mac CI
            @test (z -> exp(z)-1).(A) isa BandedMatrix
            @test bandwidths((z -> exp(z)-1).(A)) == bandwidths(A)

            @test A .+ 1 == Matrix(A) .+ 1
            @test A .+ 1 isa BandedMatrix
            @test (A .+ 1) == Matrix(A) .+ 1

            @test A ./ 1 == Matrix(A) ./ 1
            @test A ./ 1 isa BandedMatrix
            @test bandwidths(A ./ 1) == bandwidths(A)

            @test 1 .+ A == 1 .+ Matrix(A)
            @test 1 .+ A isa BandedMatrix
            @test (1 .+ A) == 1 .+ Matrix(A)
            @test 1 .\ A == 1 .\ Matrix(A)
            @test 1 .\ A isa BandedMatrix
            @test bandwidths(1 .\ A) == bandwidths(A)
            
            A = brand(10,1,l,u)
            @test A[:,1] isa Vector
            @test norm(A .- A[:,1]) == 0
            @test A ≈ A[:,1]
        end

        @testset "checkzerobands" begin
            A = brand(10,10, 2,2)
            B = brand(10,10, 1,1)
            for (l,u) in ((0,0), (0,1), (1,0))
                dest = brand(size(A)..., l,u)
                @test_throws BandError dest .= A .+ A
                @test_throws BandError dest .= A .+ B
                @test_throws BandError dest .= A
            end
        end
    end

    function test_empty(f!)
        # the function f! must not set the RHS to zero for the error check to work
        @testset "empty dest" begin
            D = brand(4, 4, -2, 1) # empty
            B = brand(size(D)...,1,2) # non-empty and non-zero bands
            @test_throws BandError f!(D, B)
            f!(D, zero(B))
            @test all(iszero, D)
        end
    end

    @testset "identity" begin
        n = 100
        A = brand(n,n,2,2)
        A.data[1,1] = NaN
        B = brand(n,n,2,2)
        B.data[1,1] = NaN
        A .= B
        @test A == B
        B = brand(n,n,1,1)
        B.data[1,1] = NaN
        A .= B
        B = brand(n,n,3,3)
        B[band(3)] .= 0
        B[band(-3)] .= 0
        B.data[1,1] = NaN
        B.data[end,end] = NaN
        A .= B
        @test A == B

        B = brand(n,n,0,3)
        B[band(3)] .= 0
        B.data[1,1] = NaN
        A .= B
        @test A == B

        B = brand(n,n,3,0)
        B[band(-3)] .= 0
        B.data[end,end] = NaN
        A .= B
        @test A == B

        B = brand(n,n,-1,1)
        A .= B
        @test A == B

        B = brand(n,n,1,-1)
        A .= B
        @test A == B

        B = brand(1,4,0,1)
        C = brand(size(B)...,0,0)
        @test_throws BandError C .= B
        @test_throws BandError C' .= B'

        @testset "empty dest" begin
            test_empty((D,B) -> D .= B)
        end

        @testset "adjtrans" begin
            @testset "empty dest" begin
                test_empty((D,B) -> D' .= B')
            end
        end
    end

    @testset "lmul!/rmul!" begin
        n = 1000
        @testset for (l,u) in ((1,1), (0,0), (1,0), (0,1), (2,-1), (-1,2), (-2,2), (-2,1))
            A = brand(n,n,l,u)
            B = brand(n,n,l+1,u+1)
            B .= (-).(A)
            @test -A isa BandedMatrix
            @test (-).(A) isa BandedMatrix
            @test bandwidths(A) == bandwidths(-A) == bandwidths((-).(A))
            @test B == -A == (-).(A)
            @test A-I isa BandedMatrix
            @test I-A isa BandedMatrix
            @test bandwidths(A-I) == bandwidths(I-A)
            @test A-I == Matrix(A) - I
            @test I-A == I - Matrix(A)
            if all(>=(0), bandwidths(A))
                @test bandwidths(A) == bandwidths(A-I)
            end
            if (l,u) == (-2,2)
                @test all(iszero, (A-I)[band(1)])
                @test all(iszero, (I-A)[band(1)])
            end

            B .= 2.0.*A
            @test norm(B-2A) == 0
            @test B == 2A == 2.0.*A
            @test 2A isa BandedMatrix
            @test 2.0.*A isa BandedMatrix
            @test bandwidths(2A) == bandwidths(2.0.*A) == bandwidths(A)

            A .= 2.0.*A
            @test A == B

            B .= A .* 2.0
            @test B ==  A*2 == A.*2.0
            @test A*2 isa BandedMatrix
            @test A .* 2.0 isa BandedMatrix
            @test bandwidths(A*2) == bandwidths(A.*2.0) == bandwidths(A)
            A .= A.*2.0
            @test A == B

            B .= A ./ 2.0
            @test B == A/2 == A ./ 2.0
            @test A/2 isa BandedMatrix
            @test A ./ 2.0 isa BandedMatrix
            @test bandwidths(A/2) == bandwidths(A ./ 2.0) == bandwidths(A)

            B .= 2.0 .\ A
            @test B == A/2 == A ./ 2.0
            @test 2\A isa BandedMatrix
            @test 2.0 .\ A isa BandedMatrix
            @test bandwidths(2\A) == bandwidths(2.0 .\ A) == bandwidths(A)

            if -l <= u
                # This doesn't work for now if there are no bands,
                # although ideally, the matrix should be all NaN
                A.data .= NaN
                lmul!(0.0,A)
                @test isnan(norm(A)) == isnan(norm(lmul!(0.0,[NaN])))
                lmul!(false,A)
                @test norm(A) == 0.0

                A.data .= NaN
                rmul!(A,0.0)
                @test isnan(norm(A)) == isnan(norm(rmul!([NaN],0.0)))
                rmul!(A,false)
                @test norm(A) == 0.0
            end
        end

        n = 100
        A = brand(n,n,2,2)
        B = brand(n,n,1,1)
        A[band(2)] .= A[band(-2)] .= 0
        B .= A ./ 2.0
        @test B == A / 2.0 == Matrix(A)/2.0

        B .= 2.0 .\ A
        @test B == 2.0 \ A == 2.0 \ Matrix(A)

        n = 100
        A = brand(n,n,2,2)
        B = brand(n,n,1,3)
        A[band(-2)] .= 0
        B .= A ./ 2.0
        @test B == A / 2.0 == Matrix(A)/2.0

        B .= 2.0 .\ A
        @test B == 2.0 \ A == 2.0 \ Matrix(A)

        A = brand(n,n,2,2)
        B = brand(n,n,3,1)
        A[band(2)] .= 0
        B .= A ./ 2.0
        @test B == A / 2.0 == Matrix(A)/2.0

        B .= 2.0 .\ A
        @test B == 2.0 \ A == 2.0 \ Matrix(A)

        @testset "empty dest" begin
            test_empty((D,B) -> D .= 2 .* B)
            test_empty((D,B) -> D .= B .* 2)
        end

        @testset "trans-adj" begin
            A = brand(5,5,1,1)
            Ã = copy(A)

            lmul!(2.0, A')
            @test A == 2Ã
            lmul!(2.0, transpose(A))
            @test A == 4Ã
            lmul!(2.0, Symmetric(A))
            @test A == 8Ã
            lmul!(2.0, Hermitian(A))
            @test A == 16Ã
            rmul!(Hermitian(A), 1/2)
            @test A == 8Ã
            rmul!(Symmetric(A), 1/2)
            @test A == 4Ã
            rmul!(transpose(A), 1/2)
            @test A == 2Ã
            rmul!(A', 1/2)
            @test A == Ã

            @testset "empty dest" begin
                test_empty((D,B) -> D' .= 2 .* B')
                test_empty((D,B) -> D' .= B' .* 2)
                test_empty((D,B) -> D' .= 2 .* B' .* 2)
                test_empty((D,B) -> D' .= 2 .* B)
                test_empty((D,B) -> D' .= B .* 2)
                test_empty((D,B) -> D' .= 2 .* B .* 2)
            end
        end
    end

    @testset "axpy!" begin
        n = 100
        A = brand(n,n,1,1)
        B = brand(n,n,2,2)
        C = brand(n,n,3,3)
        C .= A .+ B
        @test C == A + B == A .+ B  == Matrix(A) + Matrix(B)
        @test A + B isa BandedMatrix
        @test A .+ B isa BandedMatrix
        @test bandwidths(A+B) == bandwidths(A.+B) == (2,2)
        B .= A .+ B
        @test B == C

        A = brand(n,n,1,1)
        B = brand(n,n,2,2)
        C = brand(n,n,3,3)
        C .= A .* B
        @test C == A .* B  == Matrix(A) .* Matrix(B)
        @test A .* B isa BandedMatrix
        @test bandwidths(A.*B) == (1,1)
        @time B .= A .* B
        @test B == C

        n = 100
        A = brand(n,n,1,1)
        B = brand(n,n,2,2)
        B[band(2)] .= B[band(-2)] .= 0
        C = brand(n,n,1,1)
        C .= A .+ B
        @test C == A + B == A .+ B == Matrix(A) + Matrix(B)

        n = 100
        A = brand(n,n,1,1)
        B = brand(n,n,2,2)
        B[band(-2)] .= 0
        C = brand(n,n,1,2)
        C .= A .+ B
        @test C == A + B == A .+ B == Matrix(A) + Matrix(B)

        n = 100
        A = brand(n,n,1,1)
        B = brand(n,n,2,2)
        B[band(2)] .= 0
        C = brand(n,n,2,1)
        C .= A .+ B
        @test C == A + B == A .+ B == Matrix(A) + Matrix(B)

        n = 100
        A = brand(n,n,1,1)
        B = brand(n,n,2,2)
        C = brand(n,n,3,3)

        C .= 2.0 .* A .+ B
        @test C == 2A+B == 2.0.*A .+ B
        @test all(axpy!(2.0, A, copy(B)) .=== C)

        @test 2A + B isa BandedMatrix
        @test 2.0.*A .+ B isa BandedMatrix
        @test bandwidths(2A+B) == bandwidths(2.0.*A .+ B) == (2,2)
        B .= 2.0 .* A .+ B
        @test B == C

        # test with identical bandwidth
        @test axpy!(3, A, copy(A)) ≈ 4A

        @testset "trivial cases" begin
            B = brand(2,4,-1,0) # no bands in B
            B2 = brand(2,4,0,-1) # no bands in B2
            C = brand(size(B)...,1,1)
            D = copy(C)
            axpy!(0.1, B, C) # no bands in src
            @test C == D
            @test_throws BandError axpy!(0.1, C, B)
            @test_throws BandError axpy!(0.1, C, B2)
            D = copy(B)
            C .= 0
            axpy!(0.1, C, B) # no bands in dest, but src is zero
            @test B == D
        end

        @test_throws DimensionMismatch axpy!(2, brand(2,2,1,1), brand(3,3,1,1))
        @test_throws DimensionMismatch axpy!(2, brand(2,2,1,1), brand(3,3,2,2))
        @test_throws DimensionMismatch axpy!(2, brand(2,2,1,1), zeros(3,3))
    end

    @testset "gbmv!" begin
        n = 100
        x = randn(n)
        y = similar(x)
        z = similar(y)
        @testset for (l,u) in ((1,1), (-1,1), (1,-1), (-2,1), (0,1), (1,0), (0,0))
            A = brand(n,n,l,u)
            mul!(y,A,x)
            @test Matrix(A)*x ≈ y
            if l >= 0 && u >= 0
                @test all(BLAS.gbmv!('N', n, l, u, 1.0, A.data, x, 0.0, copy(y)) .===
                        ArrayLayouts.materialize!(MulAdd(1.0,A,x,0.0,similar(y))) .=== y)
            end

            z .= MulAdd(2.0,A,x,3.0,y)
            @test 2Matrix(A)*x + 3y ≈ z
            if l >= 0 && u >= 0
                @test all(BLAS.gbmv!('N', n, l, u, 2.0, A.data, x, 3.0, copy(y)) .=== z)
            end

            @test MemoryLayout(typeof(A')) == BandedRows{DenseColumnMajor}()

            mul!(y,A',x)
            @test Matrix(A')*x ≈ Matrix(A)'*x ≈ y
            if l >= 0 && u >= 0
                @test all(BLAS.gbmv!('T', n, l, u, 1.0, A.data, x, 0.0, copy(y)) .=== y)
            end

            z .= MulAdd(2.0,A',x,3.0,y)
            @test 2Matrix(A')*x + 3y ≈ z
            if l >= 0 && u >= 0
                @test all(BLAS.gbmv!('T', n, l, u, 2.0, A.data, x, 3.0, copy(y)) .=== z)
            end

            @test MemoryLayout(typeof(transpose(A))) == BandedRows{DenseColumnMajor}()

            muladd!(1.0,transpose(A),x,0.0,y)
            @test Matrix(A')*x ≈ Matrix(A)'*x ≈ y
            if l >= 0 && u >= 0
                @test all(BLAS.gbmv!('T', n, l, u, 1.0, A.data, x, 0.0, copy(y)) .=== y)
            end
        end

        n = 100
        x = randn(ComplexF64,n)
        y = similar(x)
        yc = similar(x)
        z = similar(y)
        @testset for (l,u) in ((1,1), (-1,1), (1,-1), (-2,1), (0,1), (1,0), (0,0))
            A = brand(ComplexF64,n,n,l,u)

            mul!(y,A,x)
            @test Matrix(A)*x ≈ y
            if l >= 0 && u >= 0
                @test all(BLAS.gbmv!('N', n, l, u, 1.0+0.0im, A.data, x, 0.0+0.0im, copy(y)) .=== y)
            end

            @test MemoryLayout(typeof(A')) == ConjLayout{BandedRows{DenseColumnMajor}}()

            z .= MulAdd(2.0+0.0im,A,x,3.0+0.0im,y)
            @test 2Matrix(A)*x + 3y ≈ z
            if l >= 0 && u >= 0
                @test all(BLAS.gbmv!('N', n, l, u, 2.0+0.0im, A.data, x, 3.0+0.0im, copy(y)) .=== z)
            end

            mul!(y,A',x)
            @test Matrix(A')*x ≈ Matrix(A)'*x ≈ y
            if l >= 0 && u >= 0
                @test all(BLAS.gbmv!('C', n, l, u, 1.0+0.0im, A.data, x, 0.0+0.0im, copy(y)) .=== y)
            end

            @test MemoryLayout(typeof(transpose(A))) == BandedRows{DenseColumnMajor}()

            mul!(y,transpose(A),x)
            @test Matrix(transpose(A))*x ≈ transpose(Matrix(A))*x ≈ y
            if l >= 0 && u >= 0
                @test all(BLAS.gbmv!('T', n, l, u, 1.0+0.0im, A.data, x, 0.0+0.0im, copy(y)) .=== y)
            end
        end
    end

    @testset "non-blas matvec" begin
        n = 10
        A = brand(Int,n,n,1,1)
        x = rand(Int,n)
        y = similar(x)
        mul!(y,A,x)
        @test y == Matrix(A)*x
        mul!(y,A',x)
        @test y == Matrix(A')*x
        mul!(y,transpose(A),x)
        @test y == Matrix(transpose(A))*x

        A = brand(Int,n,n,1,1) + im*brand(Int,n,n,1,1)
        x = rand(eltype(A),n)
        y = similar(x)
        mul!(y,A,x)
        @test y == Matrix(A)*x
        mul!(y,A',x)
        @test y == Matrix(A')*x
        mul!(y,transpose(A),x)
        @test y == Matrix(transpose(A))*x
    end

    @testset "gbmm!" begin
        n = 10
        A = brand(n,n,1,1)
        B = brand(n,n,2,2)
        C = brand(n,n,3,3)
        mul!(C,A,B)
        @test Matrix(C) ≈ Matrix(A)*Matrix(B)
        mul!(C,A',B)
        @test Matrix(C) ≈ Matrix(A')*Matrix(B)
        mul!(C,A,B')
        @test Matrix(C) ≈ Matrix(A)*Matrix(B')
        C = brand(n,n,4,4)
        mul!(C,A,B)
        @test Matrix(C) ≈ Matrix(A)*Matrix(B)
        B = randn(n,n)
        C = similar(B)

        mul!(C,A,B)
        @test C ≈ Matrix(A)*Matrix(B)
        mul!(C,B,A)
        @test C ≈ Matrix(B)*Matrix(A)
    end

    @testset "Subarray" begin
        n = 10
        A = brand(n,n,1,1)
        B = view(brand(2n,2n,2,0),Base.OneTo(n),1:n)
        @test BroadcastStyle(typeof(B)) == BandedStyle()

        @test A .+ B isa BandedMatrix
        @test A + B isa BandedMatrix
        @test bandwidths(A .+ B) == (2,1)
        @test A .+ B == Matrix(A) + Matrix(B)
    end

    @testset "adjtrans" begin
        n = 10
        A = brand(n,n,1,1)

        @test BroadcastStyle(typeof(A')) isa AdjOrTransStyle{typeof(adjoint),BandedStyle}
        @test BroadcastStyle(typeof(transpose(A))) isa AdjOrTransStyle{typeof(transpose),BandedStyle}

        @test A' .+ A isa BandedMatrix
        @test transpose(A) .+ A isa BandedMatrix
        @test A' .+ A == transpose(A) .+ A == Matrix(A)' .+ A

        # broadcasts over adjoints (transposes) alone are applied to the parents, so that
        # the result stays an adjoint (transpose) of a banded matrix
        C = brand(ComplexF64,n,n,1,1)
        D = brand(ComplexF64,n,n,1,1)
        Cm, Dm = Matrix(C), Matrix(D)
        α = 2+im
        @testset "$op" for op in (adjoint, transpose)
            Wrap = op === adjoint ? Adjoint : Transpose
            W, Wm = op(C), op(Cm)
            V, Vm = op(D), op(Dm)
            for (R,Rm) in ((α .* W, α .* Wm), (W .* α, Wm .* α), (W ./ α, Wm ./ α),
                           (α .\ W, α .\ Wm), ((-).(W), (-).(Wm)),
                           (W .+ V, Wm .+ Vm), (W .- V, Wm .- Vm), (W .* V, Wm .* Vm),
                           (α .* W .+ V, α .* Wm .+ Vm))
                @test R isa Wrap{ComplexF64,<:BandedMatrix}
                @test R ≈ Rm
            end
            # a broadcast that cannot be moved through the wrapper is banded as before
            @test exp.(W) isa BandedMatrix
            @test exp.(W) ≈ exp.(Wm)
            @test W .+ C isa BandedMatrix
            @test W .+ C ≈ Wm .+ Cm
            @test W .* ones(n,n) isa BandedMatrix
            @test W .* ones(n,n) ≈ Wm
        end
        @test C' .+ transpose(C) isa BandedMatrix
        @test C' .+ transpose(C) ≈ Cm' .+ transpose(Cm)
    end

    @testset "data" begin
        n = 10
        # the data outside the bands is junk that must not leak into the result
        A = BandedMatrix{Float64}(undef, (n,n), (1,1)); A.data .= NaN
        B = BandedMatrix{Float64}(undef, (n,n), (1,1)); B.data .= NaN
        for M in (A,B), b = -1:1
            M[band(b)] .= randn.()
        end
        Am, Bm = Matrix(A), Matrix(B)
        @test !any(isnan, Am)

        for (R,Rm) in ((A .+ B, Am .+ Bm), (A .- B, Am .- Bm), (A .* B, Am .* Bm),
                       (2 .* A .+ B, 2 .* Am .+ Bm))
            @test R isa BandedMatrix
            @test bandwidths(R) == (1,1)
            @test Matrix(R) == Rm
        end

        # the data is only used when the bands line up
        C = brand(n,n,2,0); Cm = Matrix(C)
        @test A .+ C ≈ Am .+ Cm
        @test bandwidths(A .+ C) == (2,1)
        @test A .* C ≈ Am .* Cm
        @test bandwidths(A .* C) == (1,0)
        @test 2 .* A .+ C ≈ 2 .* Am .+ Cm
        @test 2 .* C .+ A ≈ 2 .* Cm .+ Am

        # in place, including when the destination is one of the arguments
        D = BandedMatrix{Float64}(undef, (n,n), (1,1))
        D .= 2 .* A .+ B
        @test D ≈ 2 .* Am .+ Bm
        E = copy(B); E .= 2 .* A .+ E
        @test E ≈ 2 .* Am .+ Bm
        F = copy(A); F .= 2 .* F .+ B
        @test F ≈ 2 .* Am .+ Bm
    end

    @testset "filling the destination bands" begin
        n = 10
        b = rand(n) .+ 0.1
        Vcol = BandedMatrix(b', (0,3))'  # n×1 with bandwidths (3,0)

        @testset "column vector" begin
            B = brand(n,n,5,n-1)
            # the destination either matches the bands of the result or is wider
            for D in (BandedMatrix{Float64}(undef, (n,n), (5,n-1)),
                      BandedMatrix{Float64}(undef, (n,n), (6,n-1)))
                D .= Vcol .+ B
                @test D == Matrix(Vcol) .+ Matrix(B)
                D .= B .+ Vcol
                @test D == Matrix(B) .+ Matrix(Vcol)
            end
        end

        @testset "row vector" begin
            # a banded row vector, so that the data is not broadcast directly
            for (V,B) in ((BandedMatrix(b', (0,1)), brand(n,n,n-1,3)),
                          (BandedMatrix(b', (0,3)), brand(n,n,n-1,5)))
                for D in (BandedMatrix{Float64}(undef, (n,n), bandwidths(B)),
                          BandedMatrix{Float64}(undef, (n,n), (n-1,bandwidth(B,2)+1)))
                    D .= V .+ B
                    @test D == Matrix(V) .+ Matrix(B)
                    D .= B .+ V
                    @test D == Matrix(B) .+ Matrix(V)
                end
            end
        end

        @testset "matrices" begin
            A = brand(n,n,1,1); B = brand(n,n,1,1)
            C = BandedMatrix{Float64}(undef, (n,n), (1,1))
            C .= A .+ B
            @test C == Matrix(A) .+ Matrix(B)

            # an adjoint is not stored by columns, so the generic filling is used
            A2 = brand(n,n,-2,2); B2 = brand(n,n,0,0)
            C2 = BandedMatrix{Float64}(undef, (n,n), (3,3))
            C2 .= A2' .+ B2
            @test C2 == Matrix(A2)' .+ Matrix(B2)
            C2 .= A2 .+ B2'
            @test C2 == Matrix(A2) .+ Matrix(B2)'
        end

        @testset "axpy! outside the destination bands" begin
            @test_throws BandError axpy!(1.0, brand(n,n,1,2), brand(n,n,1,0))
            @test_throws BandError axpy!(1.0, brand(n,n,2,1), brand(n,n,0,1))
        end
    end

    @testset "vector and matrix broadcastring" begin
        n = 10
        A = brand(n,n,1,2)
        b = rand(n) .+ 0.1 # avoid zero
        Bb = BandedMatrix(b')'
        Bb2 = BandedMatrix(b', (0,3))'

        @testset "implicit dest" begin
            for A_ in (A, A'), b_ in (b, Bb, Bb2)
                @test b_ .* A_ == b_ .* Matrix(A_)
                @test isbandedresult(b_ .* A_, b_, A_)
                @test bandwidths(b_ .* A_) == bandwidths(A_)

                @test b_' .* A_ == b_' .* Matrix(A_)
                @test isbandedresult(b_' .* A_, b_', A_)
                @test bandwidths(b_' .* A_) == bandwidths(A_)

                @test permutedims(b_) .* A_ == permutedims(b_) .* Matrix(A_)
                @test isbandedresult(permutedims(b_) .* A_, permutedims(b_), A_)
                @test bandwidths(permutedims(b_) .* A_) == bandwidths(A_)

                @test A_ .* b_ == Matrix(A_) .* b_
                @test isbandedresult(A_ .* b_, A_, b_)
                @test bandwidths(A_ .* b_) == bandwidths(A_)

                @test A_ .* b_' == Matrix(A_) .* b_'
                @test isbandedresult(A_ .* b_', A_, b_')
                @test bandwidths(A_ .* b_') == bandwidths(A_)

                @test A_ .* permutedims(b_) == Matrix(A_) .* permutedims(b_)
                @test isbandedresult(A_ .* permutedims(b_), A_, permutedims(b_))
                @test bandwidths(A_ .* permutedims(b_)) == bandwidths(A_)
            end

            # division tests currently don't deal with Inf/NaN correctly,
            # so we don't divide by zero
            for A_ in (A, A'), b_ in (b, Bb)
                @test b_ .\ A_ == b_ .\ Matrix(A_)
                @test isbandedresult(b_ .\ A_, b_, A_)
                @test bandwidths(b_ .\ A_) == bandwidths(A_)
                @test A_ ./ b_ == Matrix(A_) ./ b_
                @test isbandedresult(A_ ./ b_, A_, b_)
                @test bandwidths(A_ ./ b_) == bandwidths(A_)
            end

            @test bandwidths(Broadcast.broadcasted(/, b, A)) == (9,9)
            @test isinf((b ./ A)[4,1])
            @test bandwidths(Broadcast.broadcasted(\, A,b)) == (9,9)
            @test isinf((A .\ b)[4,1])

            @test reshape(b,10,1) .* A isa BandedMatrix
            @test reshape(b,10,1) .* A == A .* reshape(b,10,1) == A .* b
            @test bandwidths(reshape(b,10,1) .* A) == bandwidths(A)
            @test bandwidths(A .* reshape(b,10,1)) == bandwidths(A)

            @test b .+ A == b .+ Matrix(A) == A .+ b

            @test bandwidths(broadcasted(+, A, b')) == (9,9)
            @test A .+ b' == b' .+ A == Matrix(A) .+ b'
            @test bandwidths(A .+ b') == bandwidths(b' .+ A)  == (9,9)

            @testset "nested broadcast" begin
                @test bandwidths((b ./ 2) .* A) == (1,2)
                @test (b ./ 2) .* A == (b ./ 2) .* Matrix(A)
            end
        end

        @testset "explicit dest" begin
            D = brand(size(A)..., (bandwidths(A) .+ 1)...)
            D .= 0

            for (A_, D_) in ((A,D), (A', D')), b_ in (b, Bb, Bb2)
                D_ .= b_ .* A_
                @test D_ == b_ .* A_

                D_ .= b_' .* A_
                @test D_ == b_' .* A_

                D_ .= permutedims(b_) .* A_
                @test D_ == permutedims(b_) .* A_

                D_ .= A_ .* b_
                @test D_ == A_ .* b_

                D_ .= A_ .* b_'
                @test D_ == A_ .* b_'

                D_ .= A_ .* permutedims(b_)
                @test D_ == A_ .* permutedims(b_)
            end
        end
    end

    @testset "views" begin
        A = BandedMatrix(Ones(10,10),(1,1))
        B = 2A
        view(A,8:10,:) .= view(B,8:10,:)
        @test A[1,1] == 1.0
        @test A[6,7] == 1.0
        @test A[7,7] == 1.0
        @test A[8,7] == 2.0

        A = BandedMatrix{Int}(undef,(10,10),(2,2));  vec(A.data) .= (1:length(A.data));
        B = BandedMatrix{Int}(undef,(10,10),(1,1));  vec(B.data) .= (1:length(B.data));
        Ã = Matrix(A); B̃ = Matrix(B)
        view(A,5:10,:) .= view(B,5:10,:)
        view(Ã,5:10,:) .= view(B̃,5:10,:)
        @test Ã == A

        A = BandedMatrix{Int}(undef,(10,10),(2,1));  vec(A.data) .= (1:length(A.data));
        B = BandedMatrix{Int}(undef,(10,10),(1,2));  vec(B.data) .= (1:length(B.data));
        @test_throws BandError view(A,5:10,:) .= view(B,5:10,:)

        A = BandedMatrix{Int}(undef,(10,10),(1,2));  vec(A.data) .= (1:length(A.data));
        B = BandedMatrix{Int}(undef,(10,10),(2,1));  vec(B.data) .= (1:length(B.data));
        @test_throws BandError view(A,5:10,:) .= view(B,5:10,:)

        A = BandedMatrix{Int}(undef,(10,10),(1,2));  vec(A.data) .= (1:length(A.data));
        B = BandedMatrix{Int}(undef,(10,10),(2,1));  vec(B.data) .= (1:length(B.data));
        view(A,3:4,2:6) .= view(B,8:9,1:5)
        @test A[3:4,2:6] == zeros(Int,2,5)
        @test A[5,4] == 16

        A = BandedMatrix{Int}(undef,(10,10),(1,2));  vec(A.data) .= (1:length(A.data));
        B = BandedMatrix{Int}(undef,(10,10),(2,1));  vec(B.data) .= (1:length(B.data));
        view(A,3:4,2:6) .= view(B,1:2,4:8)
        @test A[3:4,:] == zeros(Int,2,10)

        A = BandedMatrix{Int}(undef,(1,1),(1,1)); vec(A.data) .= 2*(1:length(A.data));
        B = BandedMatrix{Int}(undef,(1,1),(1,1)); vec(B.data) .= (1:length(B.data));
        view(A,2:1,2:1) .= view(B,2:1,2:1)
        @test A[1,1] == 4
    end

    @testset "special broasdcast" begin
        A = brand(5,5,1,1)
        b = brand(5,1,1,1)
        B = brand(1,5,1,1)
        @test A .+ b == b .+ A == Matrix(A) .+ Matrix(b)
        @test A .+ B' == B' .+ A == Matrix(A) .+ Matrix(B)'
        @test A .+ b' == b' .+ A == Matrix(A) .+ Matrix(b)'
        @test A .+ B == B .+ A == Matrix(A) .+ Matrix(B)

        @test bandwidths(A .* b) == bandwidths(A .* b') == bandwidths(b .* A) == bandwidths(b' .* A) == (1,1)
        @test A .* b == b .* A == Matrix(A) .* Matrix(b)
        @test A .* b' == b' .* A == Matrix(A) .* Matrix(b')
        @test A .* B == B .* A == Matrix(A) .* Matrix(B)
    end

    @testset "broadcast with Int (#154)" begin
        b = BandedMatrix(8Ones(10,10), (2,1))
        @test BandedMatrices._isweakzero(round,Int,b)
        @test round.(Int, b) == round.(Int,Matrix(b))
    end

    @testset "degnerate bands" begin
		A = BandedMatrix(Zeros(1,1), (0,-3))
		C = BandedMatrix(Ones(1,1), (0,0))
		C .= 0.0 .- A
		@test C == zeros(1,1)
		C .= A .- 0.0
        @test C == zeros(1,1)

        A = BandedMatrix(Eye(3,4))
        B = randn(3,4)
        bc = broadcasted(*, A, B)

        @test copyto!(similar(bc, Float64), bc) == A .* B == B .* A ==
            BandedMatrix(B, (0,0)) == Matrix(A) .* B
    end

    @testset "adding degenerate" begin
        A = BandedMatrix(1 => 1:9)
        B = BandedMatrix(-1 => 1:9)
        C = BandedMatrix(Fill(-1,10,10),(1,1))
        C .= A .+ B
        @test diag(C) == Zeros{Int}(10)
        C = BandedMatrix(Fill(-1,10,10),(1,1))
        C .= A .+ B
        @test diag(C) == Zeros{Int}(10)
    end

    @testset "nested broadcast" begin
        A = brand(5,4,2,1)
        x = randn(5)
        B = Base.Broadcast.broadcasted(*, Base.Broadcast.broadcasted(+, 2, x), A)
        @test bandwidths(B) == bandwidths(A) == bandwidths(Broadcast.materialize(B)) == (2,1)
        @test Broadcast.materialize(B) == (2 .+ x) .* Matrix(A)

        B = Base.Broadcast.broadcasted(+, Base.Broadcast.broadcasted(+, A, A), A)
        @test bandwidths(B) == bandwidths(A)
        @test (A .+ A) .+ A == 3A
    end

    @testset "ones special case" begin
        A = brand(5,4,2,1)
        @test Ones(5) .* A == A
        @test Ones(5,4) .* A == A
        @test Ones(5) .\ A == A
        @test Ones(5,4) .\ A == A
        @test Ones(5) ./ A == inv.(A)
        @test_throws DimensionMismatch Ones(3) .* A
        @test_throws DimensionMismatch Ones(3,4) .* A

        @test A .* Ones(5) == A
        @test A .* Ones(5,4) == A
        @test A ./ Ones(5) == A
        @test A ./ Ones(5,4) == A
        @test A .\ Ones(5) == inv.(A)
        @test_throws DimensionMismatch A .* Ones(3)
        @test_throws DimensionMismatch A .* Ones(3,4)
    end

    @testset "degenerate bands" begin
        A = BandedMatrix{Float64}(undef, (5, 5), (1,-1)); A.data .= NaN
        B = BandedMatrix{Float64}(undef, (5, 5), (-1,1)); B.data .= NaN
        Z = Diagonal(Zeros(5))
        copyto!(A, Z)
        copyto!(B, Z)
        @test A == B == zeros(5,5)

        a = BandedMatrix(Zeros(0,4), (-1,1))
        b = BandedMatrix(Zeros(0,4), (-1,2))
        @test a-b == a
    end

    @testset "zeros broadcasting" begin
        A = brand(5,4,2,1)
        Z = Zeros(5,4)
        @test Z .* A ≡ Z
        @test A .* Z ≡ Z
    end

    @testset "broadcasting to a band" begin
        B = brand(Int8, 6, 6, -2, 2)
        B[band(2)] .= 10
        @test all(==(10), diag(B, 2))
        @test all(==(10), B[band(2)])

        B = BandedMatrix{Int}(1=>1:4, -1=>2:5)
        B[band(1)] .= 2 .* view(B, band(-1)) .+ 4
        @test B[band(1)] == 2 .* (2:5) .+ 4

        B = brand(Int8, 2, 4, 1, 1)
        B[band(-1)] .= 2
        B[band(0)] .= 3
        B[band(1)] .= 4
        B[band(2)] .= 0
        @test B == [3 4 0 0; 2 3 4 0]

        B[band(-1)] .= 3:3
        @test all(==(3), @view B[band(-1)])
        B[band(0)] .= 4:5
        @test (@view B[band(0)]) == 4:5
        B[band(1)] .= 3:4
        @test (@view B[band(1)]) == 3:4
        B[band(1)] .= [3,4] .* 2 .+ 4
        @test (@view B[band(1)]) == [10,12]
        B[band(2)] .= [0,0]
        @test all(iszero, @view B[band(2)])
        B[band(2)] .= [0,0] .* 2
        @test all(iszero, @view B[band(2)])

        @test_throws BandError B[band(100)] .= 10
        @test_throws BandError B[band(-100)] .= 10
    end

    @testset "BigFloat l/rmul!" begin
        A = BandedMatrices._BandedMatrix(Matrix{BigFloat}(undef, 3, 5), 5, 1, 1)
        for j = axes(A,2), k = colsupport(A,j)
            A[k,j] = 1
        end
        B = 2A
        @test B == A*2
        lmul!(2, A)
        @test A == B
        rmul!(A, 2)
        @test A == 2B
    end

    @testset "broadcasting a dimension of length 1 (#473)" begin
        A = BandedMatrix([1.0; 2.0;;], (1, 0))
        for b in ([3.0], fill(3.0, 1, 1))
            @test A .* b == b .* A == [3.0; 6.0;;]
            @test bandwidths(A .* b) == (1, 0)
        end
        @test A * Diagonal([3.0]) == [3.0; 6.0;;]
        @test A / Diagonal([2.0]) == [0.5; 1.0;;]

        C = brand(5, 4, 2, 1)
        for b in ([3.0], fill(3.0, 1, 1))
            @test C .* b == b .* C == 3Matrix(C)
            @test bandwidths(C .* b) == bandwidths(C)
        end
    end

    @testset "expanding a matrix of size 1 along a dimension in-place" begin
        B = BandedMatrix([2.0 3.0], (0,1))
        for a in (B, Matrix(B)', B', BandedMatrix(fill(2.0, 1, 1), (0,0)))
            m, n = size(a,1) == 1 ? (2, size(a,2)) : (size(a,1), 2)
            expected = Matrix(a) .* ones(m,n)
            for D in (BandedMatrix(zeros(m,n), (m-1,n-1)), zeros(m,n))
                @test (D .= a) == expected
                @test (D .= identity.(a)) == expected
                @test (D .= 2 .* a) == 2expected
                @test (D .= a .* 2) == 2expected
                @test (D .= a .+ 1) == expected .+ 1
                v = collect(1.0:m)
                @test (D .= v .* a) == v .* expected
                @test (D .= a .* v) == v .* expected
            end
        end

        # neither argument has the size of the destination
        A = BandedMatrix(fill(2.0, 1, 1), (0,0))
        C = BandedMatrix([1.0 4.0], (0,1))
        for (a, b) in ((A, C), (C, A), (C, C), (C, C'), (C', C))
            m, n = length.(Base.Broadcast.combine_axes(a, b, zeros(2,2)))
            expected = (Matrix(a) .* ones(m,n)) .* (Matrix(b) .* ones(m,n))
            D = BandedMatrix(zeros(m,n), (m-1,n-1))
            @test (D .= a .* b) == expected
            @test (D .= 2 .* a .+ b) == 2 .* Matrix(a) .+ Matrix(b) .+ zeros(m,n)
        end

        # one argument of the size of the destination, the other expanded by 2 .* A .+ B
        E = BandedMatrix([1.0 2.0; 3.0 4.0], (1,1))
        D = BandedMatrix(zeros(2,2), (1,1))
        @test (D .= 2 .* C .+ E) == [3.0 10.0; 5.0 12.0]
        @test (D .= 2 .* E .+ C) == [3.0 8.0; 7.0 12.0]

        # arguments which are, or are a view of, the destination
        D = copy(E)
        @test (D .= 2 .* view(D, 1:1, :)) == [2.0 4.0; 2.0 4.0]
        D = copy(E)
        @test (D .= 2 .* C .+ D) == [3.0 10.0; 5.0 12.0]
        D = copy(E)
        @test (D .= BandedMatrix(fill(2.0, 2, 2), (1,1)) .* view(D, 1:1, :)) == [2.0 4.0; 2.0 4.0]

        # the function is called once for each entry
        calls = Ref(0)
        @test (zeros(2,2) .= (x -> calls[] += 1).(C)) == [1 3; 2 4]
        @test calls[] == 4

        # only the entries written to are looked at
        D = Any[1 2 Main; 3 4 Main]
        @test (view(D, :, 1:2) .= C) == [1 4; 1 4]
        @test D[:,3] == [Main, Main]

        # entries that do not fit in the bands throw, leaving the destination as it was
        D = BandedMatrix([5.0 0.0; 0.0 6.0], (0,0))
        for f in (() -> D .= C, () -> D .= 2 .* C, () -> D .= C .* 2, () -> D .= C .* C,
                  () -> D .= [1.0, 2.0] .* C, () -> D .= 2 .* C .+ E)
            @test_throws BandError f()
            @test D == [5.0 0.0; 0.0 6.0]
        end

        # writes stay within the bands of an adjoint
        for op in (adjoint, transpose)
            D = op(BandedMatrix(Matrix{ComplexF64}(I, 2, 2), (0,0)))
            @test (D .= BandedMatrix(zeros(1,2), (0,1))) == zeros(2,2)
            D = op(BandedMatrix(zeros(ComplexF64, 2, 2), (1,1)))
            @test (D .= BandedMatrix([1.0+im 2.0], (0,1))) == [1+im 2; 1+im 2]
        end

        # destinations whose entries are shared or fixed hold the result or are left alone
        F = BandedMatrix([1.0 2.0], (0,1))
        G = BandedMatrix(fill(3.0, 1, 2), (0,1))
        for D in (SymTridiagonal(zeros(2), zeros(1)), Symmetric(zeros(2,2)),
                  Symmetric(BandedMatrix(zeros(2,2), (1,1))), view(SymTridiagonal(zeros(2), zeros(1)), 1:2, 1:2),
                  UpperTriangular(zeros(2,2)), Diagonal(zeros(2)))
            before = Matrix(D)
            @test_throws Exception D .= exp.(F)
            @test_throws Exception D .= F .* 2
            @test_throws Exception D .= Symmetric([1.0 2.0; 2.0 1.0]) .* F
            @test D == before
        end
        for D in (SymTridiagonal(zeros(2), zeros(1)), Tridiagonal(zeros(1), zeros(2), zeros(1)))
            @test (D .= G) == fill(3.0, 2, 2)
            @test (D .= 0 .* G) == zeros(2,2)
        end
        @test (zeros(Float32, 2, 2) .= BandedMatrix([0.1 0.2], (0,1))) == Float32[0.1 0.2; 0.1 0.2]

        P = zeros(2,2)
        @test_throws ArgumentError view(P, [1,1], :) .= [1.0, 2.0] .* F
        @test P == zeros(2,2)
        D = BandedMatrices._BandedMatrix(view(zeros(3,1), :, [1,1]), 2, 1, 1)
        @test_throws ArgumentError D .= F
        @test D == zeros(2,2)

        # destinations with independent entries need no temporary, nor are their entries read
        n = 200
        r = ones(1,n)
        A = BandedMatrix(Matrix(2.0I, n, n), (0,0))
        multiply!(D, A, r) = (D .= A .* r)
        for D in (Diagonal(zeros(n)), Bidiagonal(zeros(n), zeros(n-1), :U), Tridiagonal(zeros(n-1), zeros(n), zeros(n-1)),
                  Tridiagonal(zeros(n-1), zeros(n), zeros(n-1))', view(Diagonal(zeros(n)), 1:n, 1:n),
                  UpperTriangular(zeros(n,n)), BandedMatrix(zeros(n,n), (1,1)), spzeros(n,n) + I)
            @test multiply!(D, A, r) == A
            @test (@allocated multiply!(D, A, r)) < n^2
        end
        P = Matrix{BigFloat}(undef, 2, 2)
        view(P, [2,1], :) .= BandedMatrix(ones(2,2), (1,1)) .* [2.0 3.0]
        @test P == [2 3; 2 3]

        # nor do entries that are shared have to be assigned
        D = SymTridiagonal(Vector{BigFloat}(undef, 2), Vector{BigFloat}(undef, 1))
        @test (D .= BandedMatrix(ones(2,2), (1,1)) .* ones(1,2)) == ones(2,2)
        D = SymTridiagonal(BigFloat[5, 6], BigFloat[7])
        @test_throws ArgumentError D .= F
        @test D == [5 7; 7 6]
        D = SymTridiagonal(BigFloat[5, 6], Vector{BigFloat}(undef, 1))
        @test_throws ArgumentError D .= F
        @test D.dv == [5, 6]

        # the axes of the broadcast have to be those of the destination
        for dims in ((1,1), (3,3), (2,3)), bc in (broadcasted(exp, F), broadcasted(*, F, 2),
                broadcasted(*, 2, F), broadcasted(*, [1.0], F), broadcasted(*, F, [1.0]), broadcasted(*, F, F))
            for D in (zeros(dims), BandedMatrix(zeros(dims), (1,1)))
                before = copy(D)
                @test_throws DimensionMismatch copyto!(D, bc)
                @test D == before
            end
        end
    end

    @testset "a function nonzero at zero needs every band" begin
        plusone(a, b) = a + b + 1
        for (m,n) in ((4,4), (3,5), (5,3))
            A = brand(m,n,0,0)
            M = Matrix(A)
            # one band short, above and then below the diagonal
            for (bnds, i) in (((m-1,n-2), n-1), ((m-2,n-1), 1-m))
                D = BandedMatrix(zeros(m,n), bnds)
                for f! in (D -> D .= exp.(A), D -> D .= A .+ 1, D -> D .= 1 .+ A,
                           D -> D .= plusone.(A, A))
                    @test_throws BandError(D, i) f!(D)
                end
                @test_throws BandError(D, i) D .= exp.(BandedMatrix(A')')
            end
            D = BandedMatrix(zeros(m,n), (m-1,n-1))
            @test (D .= exp.(A)) == exp.(M)
            @test (D .= A .+ 1) == M .+ 1
            @test (D .= 1 .+ A) == 1 .+ M
            @test (D .= plusone.(A, A)) == plusone.(M, M)
        end

        @testset "bands that transform to zero may be omitted" begin
            # the only band above the diagonal is stored, and holds ones and a zero
            A = BandedMatrix(0 => fill(2.0, 4), 1 => [1.0, 1.0, 1.0])
            M = Matrix(A)
            B = BandedMatrix([0.0 1.0; 0.0 0.0], (0,1))
            D = BandedMatrix(zeros(Bool,2,2), (1,0))
            @test (D .= iszero.(B)) == iszero.(Matrix(B))
            minusone(a) = a - 1
            D = BandedMatrix(zeros(4,4), (3,0))
            @test_throws BandError(D, 2) D .= minusone.(A)
            D = BandedMatrix(zeros(4,4), (3,1))
            @test_throws BandError(D, 2) D .= minusone.(A)
            U = BandedMatrix(0 => ones(4), 1 => ones(3), 2 => ones(2), 3 => ones(1))
            L = BandedMatrix(U')
            for (src, bnds) in ((U, (3,0)), (L, (0,3)))
                D = BandedMatrix(zeros(4,4), bnds)
                expected = minusone.(Matrix(src))
                @test (D .= minusone.(src)) == expected
                @test (D .= src .- 1) == expected
                @test (D .= 1 .- src) == -expected
                @test (D .= ((a, b) -> a + b - 2).(src, src)) == 2expected
            end

            # a stored zero is not zero after the function is applied
            Z = BandedMatrix(0 => ones(4), 1 => zeros(3), 2 => zeros(2), 3 => zeros(1))
            D = BandedMatrix(zeros(4,4), (3,0))
            @test_throws BandError D .= Z .- 1
            @test_throws BandError D .= 1 .- Z
            @test_throws BandError D .= minusone.(Z)
        end

        @testset "a 1x1 matrix acts as a number" begin
            f(a, b) = a + b - 1
            A = brand(1,2,-1,-1)
            D = brand(1,2,0,0)
            @test (D .= f.(fill(1.0,1,1), A)) == [0 0]
            @test (D .= f.(A, fill(1.0,1,1))) == [0 0]
        end

        @testset "dest is unchanged by a BandError" begin
            A = BandedMatrix(0 => ones(3), -1 => ones(2), -2 => ones(1))
            D = BandedMatrix(zeros(3,3), (0,2))
            D.data .= 7
            before = Matrix(D)
            @test_throws BandError D .= A .+ 1
            @test_throws BandError D .= 1 .+ A
            @test Matrix(D) == before
            # nor when the function is zero at zero
            @test_throws BandError D .= A .* 2.0
            @test Matrix(D) == before
        end

        @testset "a 1x1 matrix does not let the other argument lose bands" begin
            f(a, b) = a + b - 1
            A = BandedMatrix(fill(1.0,1,1), (0,0))
            for (B, bnds) in ((BandedMatrix([2.0 3.0 4.0], (0,2)), (1,2)),
                              (BandedMatrix(reshape([2.0, 3.0, 4.0],3,1), (2,0)), (2,1)))
                D = BandedMatrix(zeros(3,3), bnds)
                # `B` is expanded to a full matrix, which `D` cannot hold
                @test_throws BandError D .= f.(A, B)
                @test_throws BandError D .= f.(B, A)
                @test iszero(D)
            end
            @test (brand(1,2,0,1) .= f.(A, A)) == [1 1]

            # the omitted band of a smaller source may be dropped if it is transformed to zero
            B = BandedMatrix([1.0 1.0 2.0], (0,2))
            D = BandedMatrix(zeros(3,3), (2,1))
            @test (D .= ((x, y) -> x * (x - y)).(B, 2.0)) == [-1 -1 0; -1 -1 0; -1 -1 0]
        end

        @testset "nothing to hold in an empty matrix" begin
            for (m,n) in ((0,0), (0,4), (4,0))
                A = brand(m,n,0,0)
                D = brand(m,n,0,0)
                @test (D .= exp.(A)) == exp.(Matrix(A))
                @test (D .= A .+ 1) == Matrix(A) .+ 1
            end
            # the destination need not share the bandwidths of the source
            A = brand(0,4,0,1)
            D = brand(0,4,0,0)
            @test (D .= A .+ 1) == Matrix(A) .+ 1
            @test (D .= 1 .+ A) == Matrix(A) .+ 1
        end
    end
end

end # module
